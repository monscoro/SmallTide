//! Pure-Rust multi-threaded CPU NVFP4 & MXFP4 MoE expert execution pool (adapted from Basalt's
//! CPU-overlapped miss architecture, MIT).
//!
//! Computes missed NVFP4 (`dtype_tag = 0`, SwiGLU/SiTU) and MXFP4 (`dtype_tag = 4`, 2-matrix
//! `w1`/`w2` + `ClampedReLU²(16.0)`) MoE experts directly from Tier-1 host RAM slabs in parallel
//! with GPU resident-expert execution (and in NemoChonk, across the entire GDP/DSA mixer + shared
//! expert window via `shortcut_moe_pos1 = true`!).
//!
//! - Uses `q8_16` (`i8` + per-16 `f32` scale) activation quantization with automatic runtime
//!   SIMD dispatch:
//!   - **AVX-512-VNNI** (`avx512f + avx512bw + avx512vnni`): 64 elements/iter, 4 output rows fused
//!     × `M` tokens in ZMM registers via `_mm512_dpbusd_epi32`.
//!   - **AVX2 + FMA** (`avx2 + fma`): 32 elements/iter, 2 output rows fused × `M` tokens in YMM
//!     registers via `_mm256_sign_epi8` + `_mm256_maddubs_epi16` + `_mm256_madd_epi16`.
//!   - **Portable scalar** fallback on non-x86_64 (`aarch64` DGX Spark, etc.) or older CPUs.
//! - Parameterized over [`DoorbellGeometry`] so both Qwen4 (`top_k = 8`, `hidden = 2048`) and
//!   NemoChonk (`top_k = 10`, `latent = 768`) share the same persistent worker pool and
//!   graph-captured `DoorbellCoordinator`.

use smalltide_io::quant::{decode_fp8_e4m3fn, decode_ue8m0};
use smalltide_io::stide_pack::{ExpertSlabHeader, MXFP4_W2_NEURON_MAJOR_FLAG};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

// Default Qwen4 Mapped coherent DoorbellRing constants (kept exported for 1:1 backwards compatibility
// with `smalltide_qwen4_doorbell_*` in `qwen4_ops.{cuh,hip}`).
pub const DOORBELL_HEADER_BYTES: usize = 64;
pub const DOORBELL_OFF_REQ_SEQ: usize = 0;
pub const DOORBELL_OFF_DONE_SEQ: usize = 8;
pub const DOORBELL_OFF_MISS_CNT: usize = 16;
pub const DOORBELL_OFF_ROWS: usize = 20;
pub const DOORBELL_OFF_ABORT: usize = 24;
pub const DOORBELL_OFF_IDS: usize = 64;
pub const DOORBELL_OFF_WTS: usize = 192;
pub const DOORBELL_OFF_MISS_PAIR: usize = 448;
pub const DOORBELL_OFF_X_Q8: usize = 576;
pub const DOORBELL_OFF_X_SCALES: usize = 16_960;
pub const DOORBELL_OFF_OUT_F32: usize = 21_056;
pub const DOORBELL_LAYER_STRIDE: usize = 545_344;

// NemoChonk Mapped coherent DoorbellRing constants (`top_k = 10`, `rows <= 8` -> `max_pairs = 80`,
// `latent_hidden = 768`; matches `smalltide_nemochonk_doorbell_*` in `nemochonk_ops.{cuh,hip}`).
pub const NC_DOORBELL_OFF_IDS: usize = 64;
pub const NC_DOORBELL_OFF_WTS: usize = 320;
pub const NC_DOORBELL_OFF_MISS_PAIR: usize = 832;
pub const NC_DOORBELL_OFF_X_Q8: usize = 1_088;
pub const NC_DOORBELL_OFF_X_SCALES: usize = 17_472;
pub const NC_DOORBELL_OFF_OUT_F32: usize = 21_568;
pub const NC_DOORBELL_LAYER_STRIDE: usize = 267_328;

/// Per-model mapped coherent DoorbellRing layout so models with different `top_k` / `hidden`
/// share [`DoorbellCoordinator`] and [`TideExpertPager`](crate::moe_pager::TideExpertPager).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DoorbellGeometry {
    pub top_k: usize,
    pub max_pairs: usize,
    pub max_hidden: usize,
    pub header_bytes: usize,
    pub off_req_seq: usize,
    pub off_done_seq: usize,
    pub off_miss_cnt: usize,
    pub off_rows: usize,
    pub off_abort: usize,
    pub off_ids: usize,
    pub off_wts: usize,
    pub off_miss_pair: usize,
    pub off_x_q8: usize,
    pub off_x_scales: usize,
    pub off_out_f32: usize,
    pub layer_stride: usize,
}

impl DoorbellGeometry {
    pub const fn qwen4() -> Self {
        Self {
            top_k: 8,
            max_pairs: 64,
            max_hidden: 2048,
            header_bytes: DOORBELL_HEADER_BYTES,
            off_req_seq: DOORBELL_OFF_REQ_SEQ,
            off_done_seq: DOORBELL_OFF_DONE_SEQ,
            off_miss_cnt: DOORBELL_OFF_MISS_CNT,
            off_rows: DOORBELL_OFF_ROWS,
            off_abort: DOORBELL_OFF_ABORT,
            off_ids: DOORBELL_OFF_IDS,
            off_wts: DOORBELL_OFF_WTS,
            off_miss_pair: DOORBELL_OFF_MISS_PAIR,
            off_x_q8: DOORBELL_OFF_X_Q8,
            off_x_scales: DOORBELL_OFF_X_SCALES,
            off_out_f32: DOORBELL_OFF_OUT_F32,
            layer_stride: DOORBELL_LAYER_STRIDE,
        }
    }

    pub const fn nemochonk() -> Self {
        Self {
            top_k: 10,
            max_pairs: 80,
            max_hidden: 768,
            header_bytes: DOORBELL_HEADER_BYTES,
            off_req_seq: DOORBELL_OFF_REQ_SEQ,
            off_done_seq: DOORBELL_OFF_DONE_SEQ,
            off_miss_cnt: DOORBELL_OFF_MISS_CNT,
            off_rows: DOORBELL_OFF_ROWS,
            off_abort: DOORBELL_OFF_ABORT,
            off_ids: NC_DOORBELL_OFF_IDS,
            off_wts: NC_DOORBELL_OFF_WTS,
            off_miss_pair: NC_DOORBELL_OFF_MISS_PAIR,
            off_x_q8: NC_DOORBELL_OFF_X_Q8,
            off_x_scales: NC_DOORBELL_OFF_X_SCALES,
            off_out_f32: NC_DOORBELL_OFF_OUT_F32,
            layer_stride: NC_DOORBELL_LAYER_STRIDE,
        }
    }
}

/// Detected CPU SIMD tier for NVFP4 / MXFP4 matvec kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuSimdTier {
    Avx512Vnni,
    Avx2,
    Neon,
    Scalar,
}

impl CpuSimdTier {
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512bw")
                && std::is_x86_feature_detected!("avx512vnni")
            {
                return Self::Avx512Vnni;
            }
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                return Self::Avx2;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                return Self::Neon;
            }
        }
        Self::Scalar
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Avx512Vnni => "avx512-vnni",
            Self::Avx2 => "avx2",
            Self::Neon => "neon",
            Self::Scalar => "scalar",
        }
    }
}

/// 256-entry lookup table for FP8 E4M3FN block-16 scales (NVFP4).
#[inline]
fn fp8_e4m3_lut() -> &'static [f32; 256] {
    use std::sync::OnceLock;
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut t = [0.0f32; 256];
        for i in 0..256 {
            t[i] = decode_fp8_e4m3fn(i as u8);
        }
        t
    })
}

/// 256-entry lookup table for UE8M0 block-32 scales (OCP MXFP4).
#[inline]
fn ue8m0_lut() -> &'static [f32; 256] {
    use std::sync::OnceLock;
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut t = [0.0f32; 256];
        for i in 0..256 {
            t[i] = decode_ue8m0(i as u8);
        }
        t
    })
}

/// Exact `2 * E2M1` signed integer values for each 4-bit FP4 nibble `0..16`.
/// (`E2M1`: `{0, 0.5, 1, 1.5, 2, 3, 4, 6}` with sign bit 3).
const E2M1_X2_I8: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// Exact `(2 * E2M1) + 12` unsigned `[0..=24]` lookup table for zero-sign-mask `vpdpbusd`!
/// For any 4-byte activation lane `a`, `vpdpbusd(-12 * sum(a), w + 12, a) == sum(w * a)` bit-exactly!
#[cfg(target_arch = "x86_64")]
const E2M1_X2_PLUS12_U8: [u8; 16] = [12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0];

/// Quantized input activation row (`group_size = 16`, used for both NVFP4 block-16 and MXFP4 block-32).
#[derive(Clone)]
pub struct Q8Row16 {
    /// Quantized `int8` values in `[-127, 127]` (never `-128`, so `-a` never overflows `i8`!).
    pub q8: Vec<i8>,
    /// Per-16-element `0.5 * (amax / 127.0)` scale (pre-multiplied by `0.5` to cancel `2 * E2M1`!).
    pub scales: Vec<f32>,
}

impl Q8Row16 {
    pub fn quantize(x: &[f32]) -> Self {
        let n_blk = x.len() / 16;
        let mut q8 = vec![0i8; x.len()];
        let mut scales = vec![0.0f32; n_blk];
        Self::quantize_into(x, &mut q8, &mut scales);
        Self { q8, scales }
    }

    #[inline]
    pub fn quantize_into(x: &[f32], q8: &mut [i8], scales: &mut [f32]) {
        let n_blk = x.len() / 16;
        for b in 0..n_blk {
            let base = b * 16;
            let mut amax = 0.0f32;
            for i in 0..16 {
                let a = x[base + i].abs();
                if a > amax {
                    amax = a;
                }
            }
            if amax > 0.0 {
                let inv = 127.0 / amax;
                scales[b] = 0.5 * (amax / 127.0);
                for i in 0..16 {
                    q8[base + i] = (x[base + i] * inv).round().clamp(-127.0, 127.0) as i8;
                }
            } else {
                scales[b] = 0.0;
                for i in 0..16 {
                    q8[base + i] = 0;
                }
            }
        }
    }
}

/// One missed expert to execute across `rows_idx` (`1..=16` rows routing to this expert).
pub struct CpuExpertJob {
    /// Raw pointer to the read-only `slab_bytes` NVFP4 or MXFP4 slab in Tier-1 RAM.
    pub slab_ptr: usize,
    pub slab_len: usize,
    /// Indices into the batch's quantized `x` rows (`0..batch_rows`, supports prefill chunks up to 65535).
    pub row_indices: [u16; 16],
    /// Destination slot index `r * top_k + k` in `sc.moe_tmp` (matching each entry of `row_indices`).
    pub dst_slots: [u16; 16],
    /// Offset into the flat output buffer (`out_buf[out_slot * hidden ..]`) for each entry.
    pub out_indices: [u16; 16],
    pub n_rows: usize,
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn situ_f32(gate: f32, up: f32, gate_cap: f32, up_cap: f32) -> f32 {
    let g_cap = if gate_cap > 0.0 {
        gate_cap * (gate / gate_cap).tanh()
    } else {
        gate
    };
    let u_cap = if up_cap > 0.0 {
        up_cap * (up / up_cap).tanh()
    } else {
        up
    };
    g_cap * (1.0 / (1.0 + (-gate).exp())) * u_cap
}

/// Fast tanh approximation (Pade [7/6]) for the clamped-ReLU2 path (Klasse B).
/// Max |err| vs libm tanh: < 1e-4 on [0,5], saturates to +/-1.0 for |x|>=5.
/// Pinned by `test_fast_tanh_f32_error_bound`.
#[inline(always)]
fn fast_tanh_f32(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    let a = x.abs();
    if a >= 5.0 {
        return if x < 0.0 { -1.0 } else { 1.0 };
    }
    let t2 = a * a;
    let n = a * (135135.0f32 + t2 * (17325.0f32 + t2 * (378.0f32 + t2)));
    let d = 135135.0f32 + t2 * (62370.0f32 + t2 * (3150.0f32 + t2 * 28.0f32));
    let r = (n / d).min(1.0);
    if x < 0.0 { -r } else { r }
}

/// NemoChonk Clamped ReLU² (`squared_relu_tanh_clamp_scale = 16.0`): `relu(16 * tanh(x / 16))^2`.
#[inline]
fn clamped_relu2_16_f32(x: f32) -> f32 {
    if x <= 0.0 {
        0.0
    } else {
        let c = 16.0 * fast_tanh_f32(x * (1.0 / 16.0));
        c * c
    }
}

/// Portable scalar dot product of one FP4 weight row against `m` quantized `Q8Row16` inputs.
/// `scale_shift == 0` -> per-16 scale (NVFP4); `scale_shift == 1` -> per-32 scale (MXFP4).
#[allow(clippy::too_many_arguments)]
#[inline]
fn dot_fp4_multi_scalar_raw(
    w_packed_row: &[u8],
    w_scales_row: &[u8],
    scale_shift: usize,
    xq_ptrs: &[*const i8; 16],
    xs_ptrs: &[*const f32; 16],
    m: usize,
    n_blk: usize,
    lut_scale: &[f32; 256],
    out: &mut [f32; 16],
) {
    for t in 0..m {
        out[t] = 0.0;
    }
    for b in 0..n_blk {
        let ws = lut_scale[w_scales_row[b >> scale_shift] as usize];
        let w8 = &w_packed_row[b * 8..b * 8 + 8];
        let mut w16 = [0i32; 16];
        for i in 0..8 {
            let byte = w8[i];
            w16[2 * i] = E2M1_X2_I8[(byte & 0x0F) as usize] as i32;
            w16[2 * i + 1] = E2M1_X2_I8[(byte >> 4) as usize] as i32;
        }
        let base = b * 16;
        for t in 0..m {
            let xs = unsafe { *xs_ptrs[t].add(b) };
            if xs == 0.0 {
                continue;
            }
            let xq = unsafe { std::slice::from_raw_parts(xq_ptrs[t].add(base), 16) };
            let mut sum = 0i32;
            for i in 0..16 {
                sum += w16[i] * (xq[i] as i32);
            }
            out[t] += (sum as f32) * (ws * xs);
        }
    }
}

// =================================================================================================
// Clean-room AVX-512-VNNI 64-element (4x16-block) FP4 x Q8Row16 kernels (`vpmovzxbw` + biased `vpdpbusd`)
// Supports BOTH `SCALE_SHIFT = 0` (NVFP4 block-16 FP8 scales) and `SCALE_SHIFT = 1` (MXFP4 block-32 UE8M0)!
// =================================================================================================
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[inline]
unsafe fn decode_4blk_avx512_u8<const SCALE_SHIFT: usize>(
    w_packed: *const u8,
    w_scales: *const u8,
    b: usize,
    lut_plus12: std::arch::x86_64::__m512i,
    mask_0f_512: std::arch::x86_64::__m512i,
    lane_idx: std::arch::x86_64::__m512i,
    lut_scale: *const f32,
) -> (std::arch::x86_64::__m512i, std::arch::x86_64::__m512) {
    use std::arch::x86_64::*;
    let v_lo = _mm512_cvtepu8_epi16(_mm256_loadu_si256(w_packed.add(b * 8) as *const __m256i));
    let v_hi = _mm512_slli_epi16(v_lo, 4);
    let merged = _mm512_mask_mov_epi8(v_lo, 0xAAAA_AAAA_AAAA_AAAAu64, v_hi);
    let codes = _mm512_and_si512(merged, mask_0f_512);
    let w_u8 = _mm512_shuffle_epi8(lut_plus12, codes);
    let s4 = if SCALE_SHIFT == 0 {
        _mm_set_ps(
            *lut_scale.add(*w_scales.add(b + 3) as usize),
            *lut_scale.add(*w_scales.add(b + 2) as usize),
            *lut_scale.add(*w_scales.add(b + 1) as usize),
            *lut_scale.add(*w_scales.add(b) as usize),
        )
    } else {
        let sb = b >> 1;
        let u0 = *lut_scale.add(*w_scales.add(sb) as usize);
        let u1 = *lut_scale.add(*w_scales.add(sb + 1) as usize);
        _mm_set_ps(u1, u1, u0, u0)
    };
    let ws = _mm512_permutexvar_ps(lane_idx, _mm512_castps128_ps512(s4));
    (w_u8, ws)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn dot4_fp4_avx512_const<const SCALE_SHIFT: usize, const M: usize>(
    w0_p: *const u8,
    w0_s: *const u8,
    w1_p: *const u8,
    w1_s: *const u8,
    w2_p: *const u8,
    w2_s: *const u8,
    w3_p: *const u8,
    w3_s: *const u8,
    xq_ptrs: &[*const i8; 16],
    xs_ptrs: &[*const f32; 16],
    n_blk: usize,
    lut_scale: *const f32,
    out0: &mut [f32; 16],
    out1: &mut [f32; 16],
    out2: &mut [f32; 16],
    out3: &mut [f32; 16],
) {
    use std::arch::x86_64::*;
    let lut128 = _mm_loadu_si128(E2M1_X2_PLUS12_U8.as_ptr() as *const __m128i);
    let lut_plus12 = _mm512_broadcast_i32x4(lut128);
    let mask_0f = _mm512_set1_epi8(0x0F);
    let zero = _mm512_setzero_si512();
    let twelve = _mm512_set1_epi8(12);
    let lane_idx = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);

    let mut acc0 = [_mm512_setzero_ps(); M];
    let mut acc1 = [_mm512_setzero_ps(); M];
    let mut acc2 = [_mm512_setzero_ps(); M];
    let mut acc3 = [_mm512_setzero_ps(); M];

    let mut b = 0usize;
    while b + 4 <= n_blk {
        // Fast sparse-ReLU² skip when M == 1 (common single-token decode): if all 4 activation
        // scales in this 64-element tile are 0.0 (post-ReLU²), skip loading all 4 weight rows!
        if SCALE_SHIFT == 1 && M == 1 {
            let x4_chk = _mm_loadu_ps(xs_ptrs[0].add(b));
            if _mm_movemask_ps(_mm_cmp_ps(x4_chk, _mm_setzero_ps(), _CMP_NEQ_OQ)) == 0 {
                b += 4;
                continue;
            }
        }
        let w_off = b * 8;
        _mm_prefetch(w0_p.add(w_off + 128) as *const i8, _MM_HINT_T0);
        _mm_prefetch(w1_p.add(w_off + 128) as *const i8, _MM_HINT_T0);
        _mm_prefetch(w2_p.add(w_off + 128) as *const i8, _MM_HINT_T0);
        _mm_prefetch(w3_p.add(w_off + 128) as *const i8, _MM_HINT_T0);

        let (w0, ws0) = decode_4blk_avx512_u8::<SCALE_SHIFT>(w0_p, w0_s, b, lut_plus12, mask_0f, lane_idx, lut_scale);
        let (w1, ws1) = decode_4blk_avx512_u8::<SCALE_SHIFT>(w1_p, w1_s, b, lut_plus12, mask_0f, lane_idx, lut_scale);
        let (w2, ws2) = decode_4blk_avx512_u8::<SCALE_SHIFT>(w2_p, w2_s, b, lut_plus12, mask_0f, lane_idx, lut_scale);
        let (w3, ws3) = decode_4blk_avx512_u8::<SCALE_SHIFT>(w3_p, w3_s, b, lut_plus12, mask_0f, lane_idx, lut_scale);

        let base = b * 16;
        for t in 0..M {
            let a = _mm512_loadu_si512(xq_ptrs[t].add(base) as *const __m512i);
            let x4 = _mm_loadu_ps(xs_ptrs[t].add(b));
            let xs = _mm512_permutexvar_ps(lane_idx, _mm512_castps128_ps512(x4));
            let neg_bias = _mm512_sub_epi32(zero, _mm512_dpbusd_epi32(zero, twelve, a));

            let p0 = _mm512_dpbusd_epi32(neg_bias, w0, a);
            acc0[t] = _mm512_fmadd_ps(_mm512_mul_ps(ws0, xs), _mm512_cvtepi32_ps(p0), acc0[t]);

            let p1 = _mm512_dpbusd_epi32(neg_bias, w1, a);
            acc1[t] = _mm512_fmadd_ps(_mm512_mul_ps(ws1, xs), _mm512_cvtepi32_ps(p1), acc1[t]);

            let p2 = _mm512_dpbusd_epi32(neg_bias, w2, a);
            acc2[t] = _mm512_fmadd_ps(_mm512_mul_ps(ws2, xs), _mm512_cvtepi32_ps(p2), acc2[t]);

            let p3 = _mm512_dpbusd_epi32(neg_bias, w3, a);
            acc3[t] = _mm512_fmadd_ps(_mm512_mul_ps(ws3, xs), _mm512_cvtepi32_ps(p3), acc3[t]);
        }
        b += 4;
    }
    for t in 0..M {
        out0[t] = _mm512_reduce_add_ps(acc0[t]);
        out1[t] = _mm512_reduce_add_ps(acc1[t]);
        out2[t] = _mm512_reduce_add_ps(acc2[t]);
        out3[t] = _mm512_reduce_add_ps(acc3[t]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn dot2_fp4_avx512_const<const SCALE_SHIFT: usize, const M: usize>(
    w0_p: *const u8,
    w0_s: *const u8,
    w1_p: *const u8,
    w1_s: *const u8,
    xq_ptrs: &[*const i8; 16],
    xs_ptrs: &[*const f32; 16],
    n_blk: usize,
    lut_scale: *const f32,
    out0: &mut [f32; 16],
    out1: &mut [f32; 16],
) {
    use std::arch::x86_64::*;
    let lut128 = _mm_loadu_si128(E2M1_X2_PLUS12_U8.as_ptr() as *const __m128i);
    let lut_plus12 = _mm512_broadcast_i32x4(lut128);
    let mask_0f = _mm512_set1_epi8(0x0F);
    let zero = _mm512_setzero_si512();
    let twelve = _mm512_set1_epi8(12);
    let lane_idx = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);

    let mut acc0 = [_mm512_setzero_ps(); M];
    let mut acc1 = [_mm512_setzero_ps(); M];

    let mut b = 0usize;
    while b + 4 <= n_blk {
        if SCALE_SHIFT == 1 && M == 1 {
            let x4_chk = _mm_loadu_ps(xs_ptrs[0].add(b));
            if _mm_movemask_ps(_mm_cmp_ps(x4_chk, _mm_setzero_ps(), _CMP_NEQ_OQ)) == 0 {
                b += 4;
                continue;
            }
        }
        let w_off = b * 8;
        _mm_prefetch(w0_p.add(w_off + 128) as *const i8, _MM_HINT_T0);
        _mm_prefetch(w1_p.add(w_off + 128) as *const i8, _MM_HINT_T0);
        let (w0, ws0) = decode_4blk_avx512_u8::<SCALE_SHIFT>(w0_p, w0_s, b, lut_plus12, mask_0f, lane_idx, lut_scale);
        let (w1, ws1) = decode_4blk_avx512_u8::<SCALE_SHIFT>(w1_p, w1_s, b, lut_plus12, mask_0f, lane_idx, lut_scale);
        let base = b * 16;
        for t in 0..M {
            let a = _mm512_loadu_si512(xq_ptrs[t].add(base) as *const __m512i);
            let x4 = _mm_loadu_ps(xs_ptrs[t].add(b));
            let xs = _mm512_permutexvar_ps(lane_idx, _mm512_castps128_ps512(x4));
            let neg_bias = _mm512_sub_epi32(zero, _mm512_dpbusd_epi32(zero, twelve, a));

            let p0 = _mm512_dpbusd_epi32(neg_bias, w0, a);
            acc0[t] = _mm512_fmadd_ps(_mm512_mul_ps(ws0, xs), _mm512_cvtepi32_ps(p0), acc0[t]);

            let p1 = _mm512_dpbusd_epi32(neg_bias, w1, a);
            acc1[t] = _mm512_fmadd_ps(_mm512_mul_ps(ws1, xs), _mm512_cvtepi32_ps(p1), acc1[t]);
        }
        b += 4;
    }
    for t in 0..M {
        out0[t] = _mm512_reduce_add_ps(acc0[t]);
        out1[t] = _mm512_reduce_add_ps(acc1[t]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn dot2_fp4_avx512_dyn<const SCALE_SHIFT: usize>(
    w0_p: *const u8,
    w0_s: *const u8,
    w1_p: *const u8,
    w1_s: *const u8,
    xq_ptrs: &[*const i8; 16],
    xs_ptrs: &[*const f32; 16],
    m: usize,
    n_blk: usize,
    lut_scale: *const f32,
    out0: &mut [f32; 16],
    out1: &mut [f32; 16],
) {
    match m {
        1 => dot2_fp4_avx512_const::<SCALE_SHIFT, 1>(w0_p, w0_s, w1_p, w1_s, xq_ptrs, xs_ptrs, n_blk, lut_scale, out0, out1),
        2 => dot2_fp4_avx512_const::<SCALE_SHIFT, 2>(w0_p, w0_s, w1_p, w1_s, xq_ptrs, xs_ptrs, n_blk, lut_scale, out0, out1),
        3 => dot2_fp4_avx512_const::<SCALE_SHIFT, 3>(w0_p, w0_s, w1_p, w1_s, xq_ptrs, xs_ptrs, n_blk, lut_scale, out0, out1),
        4 => dot2_fp4_avx512_const::<SCALE_SHIFT, 4>(w0_p, w0_s, w1_p, w1_s, xq_ptrs, xs_ptrs, n_blk, lut_scale, out0, out1),
        5 => dot2_fp4_avx512_const::<SCALE_SHIFT, 5>(w0_p, w0_s, w1_p, w1_s, xq_ptrs, xs_ptrs, n_blk, lut_scale, out0, out1),
        6 => dot2_fp4_avx512_const::<SCALE_SHIFT, 6>(w0_p, w0_s, w1_p, w1_s, xq_ptrs, xs_ptrs, n_blk, lut_scale, out0, out1),
        7 => dot2_fp4_avx512_const::<SCALE_SHIFT, 7>(w0_p, w0_s, w1_p, w1_s, xq_ptrs, xs_ptrs, n_blk, lut_scale, out0, out1),
        8 => dot2_fp4_avx512_const::<SCALE_SHIFT, 8>(w0_p, w0_s, w1_p, w1_s, xq_ptrs, xs_ptrs, n_blk, lut_scale, out0, out1),
        _ => {
            use std::arch::x86_64::*;
            let lut128 = _mm_loadu_si128(E2M1_X2_PLUS12_U8.as_ptr() as *const __m128i);
            let lut_plus12 = _mm512_broadcast_i32x4(lut128);
            let mask_0f = _mm512_set1_epi8(0x0F);
            let zero = _mm512_setzero_si512();
            let twelve = _mm512_set1_epi8(12);
            let lane_idx = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
            let mut acc0 = [_mm512_setzero_ps(); 16];
            let mut acc1 = [_mm512_setzero_ps(); 16];
            let mut b = 0usize;
            while b + 4 <= n_blk {
                let (w0, ws0) = decode_4blk_avx512_u8::<SCALE_SHIFT>(w0_p, w0_s, b, lut_plus12, mask_0f, lane_idx, lut_scale);
                let (w1, ws1) = decode_4blk_avx512_u8::<SCALE_SHIFT>(w1_p, w1_s, b, lut_plus12, mask_0f, lane_idx, lut_scale);
                let base = b * 16;
                for t in 0..m {
                    let a = _mm512_loadu_si512(xq_ptrs[t].add(base) as *const __m512i);
                    let x4 = _mm_loadu_ps(xs_ptrs[t].add(b));
                    let xs = _mm512_permutexvar_ps(lane_idx, _mm512_castps128_ps512(x4));
                    let neg_bias = _mm512_sub_epi32(zero, _mm512_dpbusd_epi32(zero, twelve, a));
                    let p0 = _mm512_dpbusd_epi32(neg_bias, w0, a);
                    acc0[t] = _mm512_fmadd_ps(_mm512_mul_ps(ws0, xs), _mm512_cvtepi32_ps(p0), acc0[t]);
                    let p1 = _mm512_dpbusd_epi32(neg_bias, w1, a);
                    acc1[t] = _mm512_fmadd_ps(_mm512_mul_ps(ws1, xs), _mm512_cvtepi32_ps(p1), acc1[t]);
                }
                b += 4;
            }
            for t in 0..m {
                out0[t] = _mm512_reduce_add_ps(acc0[t]);
                out1[t] = _mm512_reduce_add_ps(acc1[t]);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn dot4_fp4_avx512_dyn<const SCALE_SHIFT: usize>(
    w0_p: *const u8,
    w0_s: *const u8,
    w1_p: *const u8,
    w1_s: *const u8,
    w2_p: *const u8,
    w2_s: *const u8,
    w3_p: *const u8,
    w3_s: *const u8,
    xq_ptrs: &[*const i8; 16],
    xs_ptrs: &[*const f32; 16],
    m: usize,
    n_blk: usize,
    lut_scale: *const f32,
    out0: &mut [f32; 16],
    out1: &mut [f32; 16],
    out2: &mut [f32; 16],
    out3: &mut [f32; 16],
) {
    match m {
        1 => dot4_fp4_avx512_const::<SCALE_SHIFT, 1>(w0_p, w0_s, w1_p, w1_s, w2_p, w2_s, w3_p, w3_s, xq_ptrs, xs_ptrs, n_blk, lut_scale, out0, out1, out2, out3),
        2 => dot4_fp4_avx512_const::<SCALE_SHIFT, 2>(w0_p, w0_s, w1_p, w1_s, w2_p, w2_s, w3_p, w3_s, xq_ptrs, xs_ptrs, n_blk, lut_scale, out0, out1, out2, out3),
        3 => dot4_fp4_avx512_const::<SCALE_SHIFT, 3>(w0_p, w0_s, w1_p, w1_s, w2_p, w2_s, w3_p, w3_s, xq_ptrs, xs_ptrs, n_blk, lut_scale, out0, out1, out2, out3),
        4 => dot4_fp4_avx512_const::<SCALE_SHIFT, 4>(w0_p, w0_s, w1_p, w1_s, w2_p, w2_s, w3_p, w3_s, xq_ptrs, xs_ptrs, n_blk, lut_scale, out0, out1, out2, out3),
        _ => {
            dot2_fp4_avx512_dyn::<SCALE_SHIFT>(w0_p, w0_s, w1_p, w1_s, xq_ptrs, xs_ptrs, m, n_blk, lut_scale, out0, out1);
            dot2_fp4_avx512_dyn::<SCALE_SHIFT>(w2_p, w2_s, w3_p, w3_s, xq_ptrs, xs_ptrs, m, n_blk, lut_scale, out2, out3);
        }
    }
}

// =================================================================================================
// AVX2 + FMA 32-element (2x16-block) fused 2-row FP4 x Q8Row16 kernel (`vpsignb + vpmaddubsw + vpmaddwd`)
// =================================================================================================
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    let final_sum = _mm_add_ss(sums, shuf2);
    _mm_cvtss_f32(final_sum)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn decode_2blk_avx2<const SCALE_SHIFT: usize>(
    w_packed: *const u8,
    w_scales: *const u8,
    b: usize,
    lut256: std::arch::x86_64::__m256i,
    mask_0f: std::arch::x86_64::__m128i,
    lut_scale: *const f32,
) -> (
    std::arch::x86_64::__m256i,
    std::arch::x86_64::__m256i,
    std::arch::x86_64::__m256,
) {
    use std::arch::x86_64::*;
    let q = _mm_loadu_si128(w_packed.add(b * 8) as *const __m128i);
    let lo = _mm_and_si128(q, mask_0f);
    let hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask_0f);
    let b0 = _mm_unpacklo_epi8(lo, hi);
    let b1 = _mm_unpackhi_epi8(lo, hi);
    let codes = _mm256_set_m128i(b1, b0);
    let sw = _mm256_shuffle_epi8(lut256, codes);
    let aw = _mm256_abs_epi8(sw);
    let ws = if SCALE_SHIFT == 0 {
        let s0 = *lut_scale.add(*w_scales.add(b) as usize);
        let s1 = *lut_scale.add(*w_scales.add(b + 1) as usize);
        _mm256_set_m128(_mm_set1_ps(s1), _mm_set1_ps(s0))
    } else {
        let s0 = *lut_scale.add(*w_scales.add(b >> 1) as usize);
        _mm256_set1_ps(s0)
    };
    (sw, aw, ws)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn dot2_fp4_avx2_const<const SCALE_SHIFT: usize, const M: usize>(
    w0_p: *const u8,
    w0_s: *const u8,
    w1_p: *const u8,
    w1_s: *const u8,
    xq_ptrs: &[*const i8; 16],
    xs_ptrs: &[*const f32; 16],
    n_blk: usize,
    lut_scale: *const f32,
    out0: &mut [f32; 16],
    out1: &mut [f32; 16],
) {
    use std::arch::x86_64::*;
    let lut128 = _mm_loadu_si128(E2M1_X2_I8.as_ptr() as *const __m128i);
    let lut256 = _mm256_set_m128i(lut128, lut128);
    let mask_0f = _mm_set1_epi8(0x0F);
    let ones16 = _mm256_set1_epi16(1);

    let mut acc0 = [_mm256_setzero_ps(); M];
    let mut acc1 = [_mm256_setzero_ps(); M];

    let mut b = 0usize;
    while b + 2 <= n_blk {
        if SCALE_SHIFT == 1 && M == 1 && *xs_ptrs[0].add(b) == 0.0 && *xs_ptrs[0].add(b + 1) == 0.0 {
            b += 2;
            continue;
        }
        let (sw0, aw0, ws0) = decode_2blk_avx2::<SCALE_SHIFT>(w0_p, w0_s, b, lut256, mask_0f, lut_scale);
        let (sw1, aw1, ws1) = decode_2blk_avx2::<SCALE_SHIFT>(w1_p, w1_s, b, lut256, mask_0f, lut_scale);
        let base = b * 16;
        for t in 0..M {
            let a = _mm256_loadu_si256(xq_ptrs[t].add(base) as *const __m256i);
            let xs = _mm256_set_m128(_mm_set1_ps(*xs_ptrs[t].add(b + 1)), _mm_set1_ps(*xs_ptrs[t].add(b)));

            let sa0 = _mm256_sign_epi8(a, sw0);
            let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw0, sa0), ones16);
            acc0[t] = _mm256_fmadd_ps(_mm256_mul_ps(ws0, xs), _mm256_cvtepi32_ps(p0), acc0[t]);

            let sa1 = _mm256_sign_epi8(a, sw1);
            let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw1, sa1), ones16);
            acc1[t] = _mm256_fmadd_ps(_mm256_mul_ps(ws1, xs), _mm256_cvtepi32_ps(p1), acc1[t]);
        }
        b += 2;
    }
    for t in 0..M {
        out0[t] = hsum256_ps(acc0[t]);
        out1[t] = hsum256_ps(acc1[t]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn dot2_fp4_avx2_dyn<const SCALE_SHIFT: usize>(
    w0_p: *const u8,
    w0_s: *const u8,
    w1_p: *const u8,
    w1_s: *const u8,
    xq_ptrs: &[*const i8; 16],
    xs_ptrs: &[*const f32; 16],
    m: usize,
    n_blk: usize,
    lut_scale: *const f32,
    out0: &mut [f32; 16],
    out1: &mut [f32; 16],
) {
    match m {
        1 => dot2_fp4_avx2_const::<SCALE_SHIFT, 1>(w0_p, w0_s, w1_p, w1_s, xq_ptrs, xs_ptrs, n_blk, lut_scale, out0, out1),
        2 => dot2_fp4_avx2_const::<SCALE_SHIFT, 2>(w0_p, w0_s, w1_p, w1_s, xq_ptrs, xs_ptrs, n_blk, lut_scale, out0, out1),
        3 => dot2_fp4_avx2_const::<SCALE_SHIFT, 3>(w0_p, w0_s, w1_p, w1_s, xq_ptrs, xs_ptrs, n_blk, lut_scale, out0, out1),
        4 => dot2_fp4_avx2_const::<SCALE_SHIFT, 4>(w0_p, w0_s, w1_p, w1_s, xq_ptrs, xs_ptrs, n_blk, lut_scale, out0, out1),
        _ => {
            use std::arch::x86_64::*;
            let lut128 = _mm_loadu_si128(E2M1_X2_I8.as_ptr() as *const __m128i);
            let lut256 = _mm256_set_m128i(lut128, lut128);
            let mask_0f = _mm_set1_epi8(0x0F);
            let ones16 = _mm256_set1_epi16(1);
            let mut acc0 = [_mm256_setzero_ps(); 16];
            let mut acc1 = [_mm256_setzero_ps(); 16];
            let mut b = 0usize;
            while b + 2 <= n_blk {
                let (sw0, aw0, ws0) = decode_2blk_avx2::<SCALE_SHIFT>(w0_p, w0_s, b, lut256, mask_0f, lut_scale);
                let (sw1, aw1, ws1) = decode_2blk_avx2::<SCALE_SHIFT>(w1_p, w1_s, b, lut256, mask_0f, lut_scale);
                let base = b * 16;
                for t in 0..m {
                    let a = _mm256_loadu_si256(xq_ptrs[t].add(base) as *const __m256i);
                    let xs = _mm256_set_m128(_mm_set1_ps(*xs_ptrs[t].add(b + 1)), _mm_set1_ps(*xs_ptrs[t].add(b)));
                    let sa0 = _mm256_sign_epi8(a, sw0);
                    let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw0, sa0), ones16);
                    acc0[t] = _mm256_fmadd_ps(_mm256_mul_ps(ws0, xs), _mm256_cvtepi32_ps(p0), acc0[t]);
                    let sa1 = _mm256_sign_epi8(a, sw1);
                    let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw1, sa1), ones16);
                    acc1[t] = _mm256_fmadd_ps(_mm256_mul_ps(ws1, xs), _mm256_cvtepi32_ps(p1), acc1[t]);
                }
                b += 2;
            }
            for t in 0..m {
                out0[t] = hsum256_ps(acc0[t]);
                out1[t] = hsum256_ps(acc1[t]);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn dot2_fp4_neon<const SCALE_SHIFT: usize>(
    w0_p: *const u8,
    w0_s: *const u8,
    w1_p: *const u8,
    w1_s: *const u8,
    xq_ptrs: &[*const i8; 16],
    xs_ptrs: &[*const f32; 16],
    m: usize,
    n_blk: usize,
    lut_scale: *const f32,
    out0: &mut [f32; 16],
    out1: &mut [f32; 16],
) {
    use std::arch::aarch64::*;
    let lut = vld1q_s8(E2M1_X2_I8.as_ptr());
    let mask_0f = vdup_n_u8(0x0F);
    for t in 0..m {
        out0[t] = 0.0;
        out1[t] = 0.0;
    }
    for b in 0..n_blk {
        if m == 1 && *xs_ptrs[0].add(b) == 0.0 {
            continue;
        }
        let ws0 = *lut_scale.add(*w0_s.add(b >> SCALE_SHIFT) as usize);
        let ws1 = *lut_scale.add(*w1_s.add(b >> SCALE_SHIFT) as usize);

        let raw0 = vld1_u8(w0_p.add(b * 8));
        let lo0 = vand_u8(raw0, mask_0f);
        let hi0 = vshr_n_u8::<4>(raw0);
        let idx0 = vcombine_u8(vzip1_u8(lo0, hi0), vzip2_u8(lo0, hi0));
        let wv0 = vqtbl1q_s8(lut, idx0);

        let raw1 = vld1_u8(w1_p.add(b * 8));
        let lo1 = vand_u8(raw1, mask_0f);
        let hi1 = vshr_n_u8::<4>(raw1);
        let idx1 = vcombine_u8(vzip1_u8(lo1, hi1), vzip2_u8(lo1, hi1));
        let wv1 = vqtbl1q_s8(lut, idx1);

        let base = b * 16;
        for t in 0..m {
            let xs = *xs_ptrs[t].add(b);
            if xs == 0.0 {
                continue;
            }
            let av = vld1q_s8(xq_ptrs[t].add(base));
            let p0_lo = vmull_s8(vget_low_s8(wv0), vget_low_s8(av));
            let p0_hi = vmull_high_s8(wv0, av);
            let s0_32 = vaddq_s32(vpaddlq_s16(p0_lo), vpaddlq_s16(p0_hi));
            out0[t] += (vaddvq_s32(s0_32) as f32) * (ws0 * xs);

            let p1_lo = vmull_s8(vget_low_s8(wv1), vget_low_s8(av));
            let p1_hi = vmull_high_s8(wv1, av);
            let s1_32 = vaddq_s32(vpaddlq_s16(p1_lo), vpaddlq_s16(p1_hi));
            out1[t] += (vaddvq_s32(s1_32) as f32) * (ws1 * xs);
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn dot2_fp4_dispatch<const SCALE_SHIFT: usize>(
    w0_w: &[u8],
    w0_s: &[u8],
    w1_w: &[u8],
    w1_s: &[u8],
    xq_ptrs: &[*const i8; 16],
    xs_ptrs: &[*const f32; 16],
    m: usize,
    n_blk: usize,
    lut: &[f32; 256],
    simd: CpuSimdTier,
    out0: &mut [f32; 16],
    out1: &mut [f32; 16],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if simd == CpuSimdTier::Avx512Vnni && (n_blk & 3) == 0 {
            unsafe {
                dot2_fp4_avx512_dyn::<SCALE_SHIFT>(
                    w0_w.as_ptr(),
                    w0_s.as_ptr(),
                    w1_w.as_ptr(),
                    w1_s.as_ptr(),
                    xq_ptrs,
                    xs_ptrs,
                    m,
                    n_blk,
                    lut.as_ptr(),
                    out0,
                    out1,
                );
            }
            return;
        }
        if (simd == CpuSimdTier::Avx2 || simd == CpuSimdTier::Avx512Vnni) && (n_blk & 1) == 0 {
            unsafe {
                dot2_fp4_avx2_dyn::<SCALE_SHIFT>(
                    w0_w.as_ptr(),
                    w0_s.as_ptr(),
                    w1_w.as_ptr(),
                    w1_s.as_ptr(),
                    xq_ptrs,
                    xs_ptrs,
                    m,
                    n_blk,
                    lut.as_ptr(),
                    out0,
                    out1,
                );
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if simd == CpuSimdTier::Neon {
            unsafe {
                dot2_fp4_neon::<SCALE_SHIFT>(
                    w0_w.as_ptr(),
                    w0_s.as_ptr(),
                    w1_w.as_ptr(),
                    w1_s.as_ptr(),
                    xq_ptrs,
                    xs_ptrs,
                    m,
                    n_blk,
                    lut.as_ptr(),
                    out0,
                    out1,
                );
            }
            return;
        }
    }
    let _ = simd;
    dot_fp4_multi_scalar_raw(w0_w, w0_s, SCALE_SHIFT, xq_ptrs, xs_ptrs, m, n_blk, lut, out0);
    dot_fp4_multi_scalar_raw(w1_w, w1_s, SCALE_SHIFT, xq_ptrs, xs_ptrs, m, n_blk, lut, out1);
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn dot4_fp4_dispatch<const SCALE_SHIFT: usize>(
    w0_w: &[u8],
    w0_s: &[u8],
    w1_w: &[u8],
    w1_s: &[u8],
    w2_w: &[u8],
    w2_s: &[u8],
    w3_w: &[u8],
    w3_s: &[u8],
    xq_ptrs: &[*const i8; 16],
    xs_ptrs: &[*const f32; 16],
    m: usize,
    n_blk: usize,
    lut: &[f32; 256],
    simd: CpuSimdTier,
    out0: &mut [f32; 16],
    out1: &mut [f32; 16],
    out2: &mut [f32; 16],
    out3: &mut [f32; 16],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if simd == CpuSimdTier::Avx512Vnni && (n_blk & 3) == 0 {
            unsafe {
                dot4_fp4_avx512_dyn::<SCALE_SHIFT>(
                    w0_w.as_ptr(),
                    w0_s.as_ptr(),
                    w1_w.as_ptr(),
                    w1_s.as_ptr(),
                    w2_w.as_ptr(),
                    w2_s.as_ptr(),
                    w3_w.as_ptr(),
                    w3_s.as_ptr(),
                    xq_ptrs,
                    xs_ptrs,
                    m,
                    n_blk,
                    lut.as_ptr(),
                    out0,
                    out1,
                    out2,
                    out3,
                );
            }
            return;
        }
    }
    dot2_fp4_dispatch::<SCALE_SHIFT>(w0_w, w0_s, w1_w, w1_s, xq_ptrs, xs_ptrs, m, n_blk, lut, simd, out0, out1);
    dot2_fp4_dispatch::<SCALE_SHIFT>(w2_w, w2_s, w3_w, w3_s, xq_ptrs, xs_ptrs, m, n_blk, lut, simd, out2, out3);
}

#[inline]
unsafe fn quantize_blk16_f32(vals: &[f32; 16], q8_dst: *mut i8, sc_dst: *mut f32) {
    let mut amax = 0.0f32;
    for &v in vals.iter() {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    if amax > 0.0 {
        let inv = 127.0 / amax;
        *sc_dst = 0.5 * (amax / 127.0);
        for i in 0..16 {
            *q8_dst.add(i) = (vals[i] * inv).round().clamp(-127.0, 127.0) as i8;
        }
    } else {
        *sc_dst = 0.0;
        for i in 0..16 {
            *q8_dst.add(i) = 0;
        }
    }
}

/// Phase-1 intermediate compute (`inter_begin..inter_end`):
/// - `hdr.dtype_tag == 4` (`MXFP4`): 2-matrix `w1` (`inter` rows, UE8M0 block-32 scales) + `ClampedReLU²(16.0)`.
///   - When `hdr._reserved[0] == MXFP4_W2_NEURON_MAJOR_FLAG`, writes exact FP32 `mid` straight to
///     `mid_f32_ptrs` (skipping `Q8Row16` quantization completely!).
///   - When `hdr._reserved[0] == 0` (v0 row-major `W2`), quantizes `mid` inline to `Q8Row16`.
/// - `hdr.dtype_tag == 0` (`NVFP4`): interleaved `w13` (`2 * inter` rows, FP8 block-16 scales) + `SwiGLU`/`SiTU`.
#[allow(clippy::too_many_arguments)]
fn compute_w13_chunk_q8(
    slab: &[u8],
    hdr: &ExpertSlabHeader,
    hidden: usize,
    inter_begin: usize,
    inter_end: usize,
    xq_ptrs: &[*const i8; 16],
    xs_ptrs: &[*const f32; 16],
    m: usize,
    mid_q8_ptrs: &[*mut i8; 16],
    mid_sc_ptrs: &[*mut f32; 16],
    mid_f32_ptrs: &[*mut f32; 16],
    simd: CpuSimdTier,
) {
    let n_blk = hidden / 16;
    let w_stride = hidden / 2;
    let w13_w = &slab[hdr.w13_weight_offset as usize..];
    let w13_s = &slab[hdr.w13_scale_offset as usize..];

    if hdr.dtype_tag == 4 {
        // OCP MXFP4 (`w1 [inter, hidden/2]`, `w1_scale [inter, hidden/32]`, Clamped ReLU² 16.0).
        let s_stride = hidden / 32;
        let lut = ue8m0_lut();
        let mut y0 = [0.0f32; 16];
        let mut y1 = [0.0f32; 16];
        let mut y2 = [0.0f32; 16];
        let mut y3 = [0.0f32; 16];

        if hdr._reserved[0] == MXFP4_W2_NEURON_MAJOR_FLAG {
            let mut r0 = inter_begin;
            while r0 + 4 <= inter_end {
                let r1 = r0 + 1;
                let r2 = r0 + 2;
                let r3 = r0 + 3;
                dot4_fp4_dispatch::<1>(
                    &w13_w[r0 * w_stride..(r0 + 1) * w_stride],
                    &w13_s[r0 * s_stride..(r0 + 1) * s_stride],
                    &w13_w[r1 * w_stride..(r1 + 1) * w_stride],
                    &w13_s[r1 * s_stride..(r1 + 1) * s_stride],
                    &w13_w[r2 * w_stride..(r2 + 1) * w_stride],
                    &w13_s[r2 * s_stride..(r2 + 1) * s_stride],
                    &w13_w[r3 * w_stride..(r3 + 1) * w_stride],
                    &w13_s[r3 * s_stride..(r3 + 1) * s_stride],
                    xq_ptrs,
                    xs_ptrs,
                    m,
                    n_blk,
                    lut,
                    simd,
                    &mut y0,
                    &mut y1,
                    &mut y2,
                    &mut y3,
                );
                for t in 0..m {
                    unsafe {
                        let dst = mid_f32_ptrs[t].add(r0);
                        *dst = clamped_relu2_16_f32(y0[t]);
                        *dst.add(1) = clamped_relu2_16_f32(y1[t]);
                        *dst.add(2) = clamped_relu2_16_f32(y2[t]);
                        *dst.add(3) = clamped_relu2_16_f32(y3[t]);
                    }
                }
                r0 += 4;
            }
            return;
        }

        let mut act_blk = [[0.0f32; 16]; 16];

        let mut j0 = inter_begin;
        while j0 + 16 <= inter_end {
            let mut k = 0usize;
            while k < 16 {
                let r0 = j0 + k;
                let r1 = r0 + 1;
                let r2 = r0 + 2;
                let r3 = r0 + 3;
                dot4_fp4_dispatch::<1>(
                    &w13_w[r0 * w_stride..(r0 + 1) * w_stride],
                    &w13_s[r0 * s_stride..(r0 + 1) * s_stride],
                    &w13_w[r1 * w_stride..(r1 + 1) * w_stride],
                    &w13_s[r1 * s_stride..(r1 + 1) * s_stride],
                    &w13_w[r2 * w_stride..(r2 + 1) * w_stride],
                    &w13_s[r2 * s_stride..(r2 + 1) * s_stride],
                    &w13_w[r3 * w_stride..(r3 + 1) * w_stride],
                    &w13_s[r3 * s_stride..(r3 + 1) * s_stride],
                    xq_ptrs,
                    xs_ptrs,
                    m,
                    n_blk,
                    lut,
                    simd,
                    &mut y0,
                    &mut y1,
                    &mut y2,
                    &mut y3,
                );
                for t in 0..m {
                    act_blk[t][k] = clamped_relu2_16_f32(y0[t]);
                    act_blk[t][k + 1] = clamped_relu2_16_f32(y1[t]);
                    act_blk[t][k + 2] = clamped_relu2_16_f32(y2[t]);
                    act_blk[t][k + 3] = clamped_relu2_16_f32(y3[t]);
                }
                k += 4;
            }
            let blk_idx = j0 >> 4;
            for t in 0..m {
                unsafe {
                    quantize_blk16_f32(&act_blk[t], mid_q8_ptrs[t].add(j0), mid_sc_ptrs[t].add(blk_idx));
                }
            }
            j0 += 16;
        }
        return;
    }

    // NVFP4 (`w13 [2*inter, hidden/2]`, `w13_scale [2*inter, hidden/16]`, SwiGLU / SiTU).
    let s_stride = hidden / 16;
    let w_outer_gate = hdr.w13_outer_scale;
    let w_outer_up = if hdr._reserved[0] != 0 {
        f32::from_bits(hdr._reserved[0])
    } else {
        hdr.w13_outer_scale
    };
    let plain_swiglu = (hdr._reserved[1] & 1) != 0;
    let lut = fp8_e4m3_lut();

    let mut g0_vals = [0.0f32; 16];
    let mut u0_vals = [0.0f32; 16];
    let mut g1_vals = [0.0f32; 16];
    let mut u1_vals = [0.0f32; 16];
    let mut act_blk = [[0.0f32; 16]; 16];

    let mut j0 = inter_begin;
    while j0 + 16 <= inter_end {
        let mut k = 0usize;
        while k < 16 {
            let r0 = (j0 + k) * 2;
            let r1 = r0 + 1;
            let r2 = r0 + 2;
            let r3 = r0 + 3;
            dot4_fp4_dispatch::<0>(
                &w13_w[r0 * w_stride..(r0 + 1) * w_stride],
                &w13_s[r0 * s_stride..(r0 + 1) * s_stride],
                &w13_w[r1 * w_stride..(r1 + 1) * w_stride],
                &w13_s[r1 * s_stride..(r1 + 1) * s_stride],
                &w13_w[r2 * w_stride..(r2 + 1) * w_stride],
                &w13_s[r2 * s_stride..(r2 + 1) * s_stride],
                &w13_w[r3 * w_stride..(r3 + 1) * w_stride],
                &w13_s[r3 * s_stride..(r3 + 1) * s_stride],
                xq_ptrs,
                xs_ptrs,
                m,
                n_blk,
                lut,
                simd,
                &mut g0_vals,
                &mut u0_vals,
                &mut g1_vals,
                &mut u1_vals,
            );
            for t in 0..m {
                let g0 = g0_vals[t] * w_outer_gate;
                let u0 = u0_vals[t] * w_outer_up;
                let g1 = g1_vals[t] * w_outer_gate;
                let u1 = u1_vals[t] * w_outer_up;
                if plain_swiglu {
                    act_blk[t][k] = silu_f32(g0) * u0;
                    act_blk[t][k + 1] = silu_f32(g1) * u1;
                } else {
                    act_blk[t][k] = situ_f32(g0, u0, 4.0, 25.0);
                    act_blk[t][k + 1] = situ_f32(g1, u1, 4.0, 25.0);
                }
            }
            k += 2;
        }
        let blk_idx = j0 >> 4;
        for t in 0..m {
            unsafe {
                quantize_blk16_f32(&act_blk[t], mid_q8_ptrs[t].add(j0), mid_sc_ptrs[t].add(blk_idx));
            }
        }
        j0 += 16;
    }
}

/// Phase-2 `w2` (`h_begin..h_end`, 4 output rows fused!) for one NVFP4 or MXFP4 expert across `m` rows.
#[allow(clippy::too_many_arguments)]
fn compute_w2_chunk_raw(
    slab: &[u8],
    hdr: &ExpertSlabHeader,
    inter: usize,
    h_begin: usize,
    h_end: usize,
    xq_ptrs: &[*const i8; 16],
    xs_ptrs: &[*const f32; 16],
    m: usize,
    out_ptrs: &[*mut f32; 16],
    simd: CpuSimdTier,
) {
    let n_blk = inter / 16;
    let w_stride = inter / 2;
    let w2_w = &slab[hdr.w2_weight_offset as usize..];
    let w2_s = &slab[hdr.w2_scale_offset as usize..];
    let mut v0 = [0.0f32; 16];
    let mut v1 = [0.0f32; 16];
    let mut v2 = [0.0f32; 16];
    let mut v3 = [0.0f32; 16];

    if hdr.dtype_tag == 4 {
        let s_stride = inter / 32;
        let lut = ue8m0_lut();
        let mut r = h_begin;
        while r + 4 <= h_end {
            dot4_fp4_dispatch::<1>(
                &w2_w[r * w_stride..(r + 1) * w_stride],
                &w2_s[r * s_stride..(r + 1) * s_stride],
                &w2_w[(r + 1) * w_stride..(r + 2) * w_stride],
                &w2_s[(r + 1) * s_stride..(r + 2) * s_stride],
                &w2_w[(r + 2) * w_stride..(r + 3) * w_stride],
                &w2_s[(r + 2) * s_stride..(r + 3) * s_stride],
                &w2_w[(r + 3) * w_stride..(r + 4) * w_stride],
                &w2_s[(r + 3) * s_stride..(r + 4) * s_stride],
                xq_ptrs,
                xs_ptrs,
                m,
                n_blk,
                lut,
                simd,
                &mut v0,
                &mut v1,
                &mut v2,
                &mut v3,
            );
            for t in 0..m {
                unsafe {
                    let dst = out_ptrs[t].add(r);
                    *dst = v0[t];
                    *dst.add(1) = v1[t];
                    *dst.add(2) = v2[t];
                    *dst.add(3) = v3[t];
                }
            }
            r += 4;
        }
        while r + 2 <= h_end {
            dot2_fp4_dispatch::<1>(
                &w2_w[r * w_stride..(r + 1) * w_stride],
                &w2_s[r * s_stride..(r + 1) * s_stride],
                &w2_w[(r + 1) * w_stride..(r + 2) * w_stride],
                &w2_s[(r + 1) * s_stride..(r + 2) * s_stride],
                xq_ptrs,
                xs_ptrs,
                m,
                n_blk,
                lut,
                simd,
                &mut v0,
                &mut v1,
            );
            for t in 0..m {
                unsafe {
                    *out_ptrs[t].add(r) = v0[t];
                    *out_ptrs[t].add(r + 1) = v1[t];
                }
            }
            r += 2;
        }
        if r < h_end {
            dot_fp4_multi_scalar_raw(
                &w2_w[r * w_stride..(r + 1) * w_stride],
                &w2_s[r * s_stride..(r + 1) * s_stride],
                1,
                xq_ptrs,
                xs_ptrs,
                m,
                n_blk,
                lut,
                &mut v0,
            );
            for t in 0..m {
                unsafe {
                    *out_ptrs[t].add(r) = v0[t];
                }
            }
        }
        return;
    }

    let s_stride = inter / 16;
    let w2_outer = hdr.w2_outer_scale;
    let lut = fp8_e4m3_lut();
    let mut r = h_begin;
    while r + 4 <= h_end {
        dot4_fp4_dispatch::<0>(
            &w2_w[r * w_stride..(r + 1) * w_stride],
            &w2_s[r * s_stride..(r + 1) * s_stride],
            &w2_w[(r + 1) * w_stride..(r + 2) * w_stride],
            &w2_s[(r + 1) * s_stride..(r + 2) * s_stride],
            &w2_w[(r + 2) * w_stride..(r + 3) * w_stride],
            &w2_s[(r + 2) * s_stride..(r + 3) * s_stride],
            &w2_w[(r + 3) * w_stride..(r + 4) * w_stride],
            &w2_s[(r + 3) * s_stride..(r + 4) * s_stride],
            xq_ptrs,
            xs_ptrs,
            m,
            n_blk,
            lut,
            simd,
            &mut v0,
            &mut v1,
            &mut v2,
            &mut v3,
        );
        for t in 0..m {
            unsafe {
                let dst = out_ptrs[t].add(r);
                *dst = v0[t] * w2_outer;
                *dst.add(1) = v1[t] * w2_outer;
                *dst.add(2) = v2[t] * w2_outer;
                *dst.add(3) = v3[t] * w2_outer;
            }
        }
        r += 4;
    }
    while r + 2 <= h_end {
        dot2_fp4_dispatch::<0>(
            &w2_w[r * w_stride..(r + 1) * w_stride],
            &w2_s[r * s_stride..(r + 1) * s_stride],
            &w2_w[(r + 1) * w_stride..(r + 2) * w_stride],
            &w2_s[(r + 1) * s_stride..(r + 2) * s_stride],
            xq_ptrs,
            xs_ptrs,
            m,
            n_blk,
            lut,
            simd,
            &mut v0,
            &mut v1,
        );
        for t in 0..m {
            unsafe {
                *out_ptrs[t].add(r) = v0[t] * w2_outer;
                *out_ptrs[t].add(r + 1) = v1[t] * w2_outer;
            }
        }
        r += 2;
    }
    if r < h_end {
        dot_fp4_multi_scalar_raw(
            &w2_w[r * w_stride..(r + 1) * w_stride],
            &w2_s[r * s_stride..(r + 1) * s_stride],
            0,
            xq_ptrs,
            xs_ptrs,
            m,
            n_blk,
            lut,
            &mut v0,
        );
        for t in 0..m {
            unsafe {
                *out_ptrs[t].add(r) = v0[t] * w2_outer;
            }
        }
    }
}

// =================================================================================================
// Sparse Neuron-Major MXFP4 W2 (`hdr.dtype_tag == 4 && hdr._reserved[0] == 1`)
// Zero-skip over `mid[t, k] == 0.0` (~86.14% skipped in Mistral 5 Nano), ZERO intermediate Q8 loss!
// =================================================================================================

#[allow(clippy::too_many_arguments)]
unsafe fn w2_nm_cols_scalar(
    w2_w_ptr: *const u8,
    w2_s_ptr: *const u8,
    hidden: usize,
    inter: usize,
    c_begin: usize,
    c_end: usize,
    mid_ptr: *const f32,
    out_ptr: *mut f32,
) {
    debug_assert_eq!(c_begin & 1, 0);
    debug_assert_eq!((c_end - c_begin) & 1, 0);
    let half_hidden = hidden / 2;
    let lut = ue8m0_lut();
    let mut grp = [0.0f32; 128];

    let mut c0 = c_begin;
    while c0 < c_end {
        let c1 = (c0 + 128).min(c_end);
        let cols = c1 - c0;
        let half_cols = cols / 2;
        for c in c0..c1 {
            *out_ptr.add(c) = 0.0;
        }
        for g in 0..(inter / 32) {
            let g_base = g * 32;
            let mut msk = 0u32;
            for j in 0..32 {
                if *mid_ptr.add(g_base + j) > 0.0 {
                    msk |= 1u32 << j;
                }
            }
            if msk == 0 {
                continue;
            }
            for v in &mut grp[..cols] {
                *v = 0.0;
            }
            while msk != 0 {
                let bit = msk.trailing_zeros() as usize;
                msk &= msk - 1;
                let k = g_base + bit;
                let mv = *mid_ptr.add(k);
                let wp = w2_w_ptr.add(k * half_hidden + (c0 >> 1));
                for p in 0..half_cols {
                    let b = *wp.add(p);
                    grp[2 * p] += mv * (E2M1_X2_I8[(b & 0x0F) as usize] as f32);
                    grp[2 * p + 1] += mv * (E2M1_X2_I8[(b >> 4) as usize] as f32);
                }
            }
            let sp = w2_s_ptr.add(g * hidden + c0);
            for c in 0..cols {
                let sc_half = 0.5 * lut[*sp.add(c) as usize];
                *out_ptr.add(c0 + c) += grp[c] * sc_half;
            }
        }
        c0 = c1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn unpack32_e2m1_x2_avx512(
    wp: *const u8,
    lut128: std::arch::x86_64::__m128i,
    mask_0f: std::arch::x86_64::__m128i,
) -> (std::arch::x86_64::__m512, std::arch::x86_64::__m512) {
    use std::arch::x86_64::*;
    let raw16 = _mm_loadu_si128(wp as *const __m128i);
    let lo = _mm_and_si128(raw16, mask_0f);
    let hi = _mm_and_si128(_mm_srli_epi16(raw16, 4), mask_0f);
    let i_lo = _mm_shuffle_epi8(lut128, _mm_unpacklo_epi8(lo, hi));
    let i_hi = _mm_shuffle_epi8(lut128, _mm_unpackhi_epi8(lo, hi));
    (
        _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(i_lo)),
        _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(i_hi)),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn decode16_ue8m0_half_avx512(
    sp: *const u8,
    zero_i: std::arch::x86_64::__m512i,
    i255: std::arch::x86_64::__m512i,
    half512: std::arch::x86_64::__m512,
) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let e8 = _mm_loadu_si128(sp as *const __m128i);
    let e32 = _mm512_cvtepu8_epi32(e8);
    let valid = _mm512_cmpgt_epi32_mask(e32, zero_i) & _mm512_cmpgt_epi32_mask(i255, e32);
    let sc = _mm512_castsi512_ps(_mm512_maskz_slli_epi32(valid, e32, 23));
    _mm512_mul_ps(sc, half512)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
#[allow(clippy::too_many_arguments)]
unsafe fn w2_nm_tile_avx512(
    w2_w_ptr: *const u8,
    w2_s_ptr: *const u8,
    hidden: usize,
    inter: usize,
    h_begin: usize,
    h_end: usize,
    mid_ptr: *const f32,
    out_ptr: *mut f32,
) {
    use std::arch::x86_64::*;
    let lut128 = _mm_loadu_si128(E2M1_X2_I8.as_ptr() as *const __m128i);
    let mask_0f = _mm_set1_epi8(0x0F);
    let zero512 = _mm512_setzero_ps();
    let zero_i = _mm512_setzero_si512();
    let i255 = _mm512_set1_epi32(255);
    let half512 = _mm512_set1_ps(0.5);
    let half_hidden = hidden / 2;
    let n_groups = inter / 32;

    let mut c0 = h_begin;
    while c0 + 128 <= h_end {
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut acc2 = _mm512_setzero_ps();
        let mut acc3 = _mm512_setzero_ps();
        let mut acc4 = _mm512_setzero_ps();
        let mut acc5 = _mm512_setzero_ps();
        let mut acc6 = _mm512_setzero_ps();
        let mut acc7 = _mm512_setzero_ps();

        for g in 0..n_groups {
            // Each active neuron supplies one cache line to this 128-column tile.
            // Look two groups ahead to hide the latency of sparse RAM reads.
            if g + 2 < n_groups {
                let next = (g + 2) * 32;
                let lo = _mm512_loadu_ps(mid_ptr.add(next));
                let hi = _mm512_loadu_ps(mid_ptr.add(next + 16));
                let mut active = _mm512_cmp_ps_mask(lo, zero512, _CMP_GT_OQ) as u32
                    | ((_mm512_cmp_ps_mask(hi, zero512, _CMP_GT_OQ) as u32) << 16);
                while active != 0 {
                    let k = next + active.trailing_zeros() as usize;
                    active &= active - 1;
                    _mm_prefetch(w2_w_ptr.add(k * half_hidden + (c0 >> 1)).cast(), _MM_HINT_T0);
                }
            }
            let g_base = g * 32;
            let m_lo = _mm512_cmp_ps_mask(_mm512_loadu_ps(mid_ptr.add(g_base)), zero512, _CMP_GT_OQ) as u32;
            let m_hi = _mm512_cmp_ps_mask(_mm512_loadu_ps(mid_ptr.add(g_base + 16)), zero512, _CMP_GT_OQ) as u32;
            let mut msk = m_lo | (m_hi << 16);
            if msk == 0 {
                continue;
            }
            let mut grp0 = _mm512_setzero_ps();
            let mut grp1 = _mm512_setzero_ps();
            let mut grp2 = _mm512_setzero_ps();
            let mut grp3 = _mm512_setzero_ps();
            let mut grp4 = _mm512_setzero_ps();
            let mut grp5 = _mm512_setzero_ps();
            let mut grp6 = _mm512_setzero_ps();
            let mut grp7 = _mm512_setzero_ps();

            while msk != 0 {
                let bit = msk.trailing_zeros() as usize;
                msk &= msk - 1;
                let k = g_base + bit;
                let mv = _mm512_set1_ps(*mid_ptr.add(k));
                let wp = w2_w_ptr.add(k * half_hidden + (c0 >> 1));

                let (w0, w1) = unpack32_e2m1_x2_avx512(wp, lut128, mask_0f);
                let (w2, w3) = unpack32_e2m1_x2_avx512(wp.add(16), lut128, mask_0f);
                let (w4, w5) = unpack32_e2m1_x2_avx512(wp.add(32), lut128, mask_0f);
                let (w6, w7) = unpack32_e2m1_x2_avx512(wp.add(48), lut128, mask_0f);

                grp0 = _mm512_fmadd_ps(mv, w0, grp0);
                grp1 = _mm512_fmadd_ps(mv, w1, grp1);
                grp2 = _mm512_fmadd_ps(mv, w2, grp2);
                grp3 = _mm512_fmadd_ps(mv, w3, grp3);
                grp4 = _mm512_fmadd_ps(mv, w4, grp4);
                grp5 = _mm512_fmadd_ps(mv, w5, grp5);
                grp6 = _mm512_fmadd_ps(mv, w6, grp6);
                grp7 = _mm512_fmadd_ps(mv, w7, grp7);
            }

            let sp = w2_s_ptr.add(g * hidden + c0);
            acc0 = _mm512_fmadd_ps(grp0, decode16_ue8m0_half_avx512(sp, zero_i, i255, half512), acc0);
            acc1 = _mm512_fmadd_ps(grp1, decode16_ue8m0_half_avx512(sp.add(16), zero_i, i255, half512), acc1);
            acc2 = _mm512_fmadd_ps(grp2, decode16_ue8m0_half_avx512(sp.add(32), zero_i, i255, half512), acc2);
            acc3 = _mm512_fmadd_ps(grp3, decode16_ue8m0_half_avx512(sp.add(48), zero_i, i255, half512), acc3);
            acc4 = _mm512_fmadd_ps(grp4, decode16_ue8m0_half_avx512(sp.add(64), zero_i, i255, half512), acc4);
            acc5 = _mm512_fmadd_ps(grp5, decode16_ue8m0_half_avx512(sp.add(80), zero_i, i255, half512), acc5);
            acc6 = _mm512_fmadd_ps(grp6, decode16_ue8m0_half_avx512(sp.add(96), zero_i, i255, half512), acc6);
            acc7 = _mm512_fmadd_ps(grp7, decode16_ue8m0_half_avx512(sp.add(112), zero_i, i255, half512), acc7);
        }

        let dst = out_ptr.add(c0);
        _mm512_storeu_ps(dst, acc0);
        _mm512_storeu_ps(dst.add(16), acc1);
        _mm512_storeu_ps(dst.add(32), acc2);
        _mm512_storeu_ps(dst.add(48), acc3);
        _mm512_storeu_ps(dst.add(64), acc4);
        _mm512_storeu_ps(dst.add(80), acc5);
        _mm512_storeu_ps(dst.add(96), acc6);
        _mm512_storeu_ps(dst.add(112), acc7);
        c0 += 128;
    }

    while c0 + 32 <= h_end {
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        for g in 0..n_groups {
            let g_base = g * 32;
            let m_lo = _mm512_cmp_ps_mask(_mm512_loadu_ps(mid_ptr.add(g_base)), zero512, _CMP_GT_OQ) as u32;
            let m_hi = _mm512_cmp_ps_mask(_mm512_loadu_ps(mid_ptr.add(g_base + 16)), zero512, _CMP_GT_OQ) as u32;
            let mut msk = m_lo | (m_hi << 16);
            if msk == 0 {
                continue;
            }
            let mut grp0 = _mm512_setzero_ps();
            let mut grp1 = _mm512_setzero_ps();
            while msk != 0 {
                let bit = msk.trailing_zeros() as usize;
                msk &= msk - 1;
                let k = g_base + bit;
                let mv = _mm512_set1_ps(*mid_ptr.add(k));
                let wp = w2_w_ptr.add(k * half_hidden + (c0 >> 1));
                let (w0, w1) = unpack32_e2m1_x2_avx512(wp, lut128, mask_0f);
                grp0 = _mm512_fmadd_ps(mv, w0, grp0);
                grp1 = _mm512_fmadd_ps(mv, w1, grp1);
            }
            let sp = w2_s_ptr.add(g * hidden + c0);
            acc0 = _mm512_fmadd_ps(grp0, decode16_ue8m0_half_avx512(sp, zero_i, i255, half512), acc0);
            acc1 = _mm512_fmadd_ps(grp1, decode16_ue8m0_half_avx512(sp.add(16), zero_i, i255, half512), acc1);
        }
        _mm512_storeu_ps(out_ptr.add(c0), acc0);
        _mm512_storeu_ps(out_ptr.add(c0 + 16), acc1);
        c0 += 32;
    }

    if c0 < h_end {
        w2_nm_cols_scalar(w2_w_ptr, w2_s_ptr, hidden, inter, c0, h_end, mid_ptr, out_ptr);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn decode8_ue8m0_half_avx2(
    sp: *const u8,
    zero_i: std::arch::x86_64::__m256i,
    i255: std::arch::x86_64::__m256i,
    half256: std::arch::x86_64::__m256,
) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let e8 = _mm_loadl_epi64(sp as *const __m128i);
    let e32 = _mm256_cvtepu8_epi32(e8);
    let valid = _mm256_and_si256(_mm256_cmpgt_epi32(e32, zero_i), _mm256_cmpgt_epi32(i255, e32));
    let sc = _mm256_castsi256_ps(_mm256_and_si256(valid, _mm256_slli_epi32(e32, 23)));
    _mm256_mul_ps(sc, half256)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn w2_nm_tile_avx2(
    w2_w_ptr: *const u8,
    w2_s_ptr: *const u8,
    hidden: usize,
    inter: usize,
    h_begin: usize,
    h_end: usize,
    mid_ptr: *const f32,
    out_ptr: *mut f32,
) {
    use std::arch::x86_64::*;
    let lut128 = _mm_loadu_si128(E2M1_X2_I8.as_ptr() as *const __m128i);
    let mask_0f = _mm_set1_epi8(0x0F);
    let zero256 = _mm256_setzero_ps();
    let zero_i = _mm256_setzero_si256();
    let i255 = _mm256_set1_epi32(255);
    let half256 = _mm256_set1_ps(0.5);
    let half_hidden = hidden / 2;
    let n_groups = inter / 32;

    let mut c0 = h_begin;
    while c0 + 32 <= h_end {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();

        for g in 0..n_groups {
            // P2.1: sparse lookahead prefetch (mirrors AVX-512 path). Active-neuron rows
            // are irregular 384B jumps; prefetch 2 groups ahead hides DDR4 latency on Zen2.
            if g + 2 < n_groups {
                let next = (g + 2) * 32;
                let n0 = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(mid_ptr.add(next)), zero256, _CMP_GT_OQ)) as u32;
                let n1 = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(mid_ptr.add(next + 8)), zero256, _CMP_GT_OQ)) as u32;
                let n2 = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(mid_ptr.add(next + 16)), zero256, _CMP_GT_OQ)) as u32;
                let n3 = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(mid_ptr.add(next + 24)), zero256, _CMP_GT_OQ)) as u32;
                let mut active = n0 | (n1 << 8) | (n2 << 16) | (n3 << 24);
                while active != 0 {
                    let k = next + active.trailing_zeros() as usize;
                    active &= active - 1;
                    _mm_prefetch(w2_w_ptr.add(k * half_hidden + (c0 >> 1)).cast(), _MM_HINT_T0);
                }
            }
            let g_base = g * 32;
            let m0 = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(mid_ptr.add(g_base)), zero256, _CMP_GT_OQ)) as u32;
            let m1 = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(mid_ptr.add(g_base + 8)), zero256, _CMP_GT_OQ)) as u32;
            let m2 = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(mid_ptr.add(g_base + 16)), zero256, _CMP_GT_OQ)) as u32;
            let m3 = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(mid_ptr.add(g_base + 24)), zero256, _CMP_GT_OQ)) as u32;
            let mut msk = m0 | (m1 << 8) | (m2 << 16) | (m3 << 24);
            if msk == 0 {
                continue;
            }
            let mut grp0 = _mm256_setzero_ps();
            let mut grp1 = _mm256_setzero_ps();
            let mut grp2 = _mm256_setzero_ps();
            let mut grp3 = _mm256_setzero_ps();

            while msk != 0 {
                let bit = msk.trailing_zeros() as usize;
                msk &= msk - 1;
                let k = g_base + bit;
                let mv = _mm256_set1_ps(*mid_ptr.add(k));
                let wp = w2_w_ptr.add(k * half_hidden + (c0 >> 1));

                let raw16 = _mm_loadu_si128(wp as *const __m128i);
                let lo = _mm_and_si128(raw16, mask_0f);
                let hi = _mm_and_si128(_mm_srli_epi16(raw16, 4), mask_0f);
                let i01 = _mm_shuffle_epi8(lut128, _mm_unpacklo_epi8(lo, hi));
                let i23 = _mm_shuffle_epi8(lut128, _mm_unpackhi_epi8(lo, hi));

                let w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(i01));
                let w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(i01, 8)));
                let w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(i23));
                let w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(i23, 8)));

                grp0 = _mm256_fmadd_ps(mv, w0, grp0);
                grp1 = _mm256_fmadd_ps(mv, w1, grp1);
                grp2 = _mm256_fmadd_ps(mv, w2, grp2);
                grp3 = _mm256_fmadd_ps(mv, w3, grp3);
            }

            let sp = w2_s_ptr.add(g * hidden + c0);
            acc0 = _mm256_fmadd_ps(grp0, decode8_ue8m0_half_avx2(sp, zero_i, i255, half256), acc0);
            acc1 = _mm256_fmadd_ps(grp1, decode8_ue8m0_half_avx2(sp.add(8), zero_i, i255, half256), acc1);
            acc2 = _mm256_fmadd_ps(grp2, decode8_ue8m0_half_avx2(sp.add(16), zero_i, i255, half256), acc2);
            acc3 = _mm256_fmadd_ps(grp3, decode8_ue8m0_half_avx2(sp.add(24), zero_i, i255, half256), acc3);
        }

        let dst = out_ptr.add(c0);
        _mm256_storeu_ps(dst, acc0);
        _mm256_storeu_ps(dst.add(8), acc1);
        _mm256_storeu_ps(dst.add(16), acc2);
        _mm256_storeu_ps(dst.add(24), acc3);
        c0 += 32;
    }

    if c0 < h_end {
        w2_nm_cols_scalar(w2_w_ptr, w2_s_ptr, hidden, inter, c0, h_end, mid_ptr, out_ptr);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn w2_nm_tile_neon(
    w2_w_ptr: *const u8,
    w2_s_ptr: *const u8,
    hidden: usize,
    inter: usize,
    h_begin: usize,
    h_end: usize,
    mid_ptr: *const f32,
    out_ptr: *mut f32,
) {
    use std::arch::aarch64::*;
    let lut = vld1q_s8(E2M1_X2_I8.as_ptr());
    let mask_0f = vdupq_n_u8(0x0F);
    let lut_sc = ue8m0_lut();
    let half_hidden = hidden / 2;
    let n_groups = inter / 32;

    let mut c0 = h_begin;
    while c0 + 32 <= h_end {
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut acc2 = vdupq_n_f32(0.0);
        let mut acc3 = vdupq_n_f32(0.0);
        let mut acc4 = vdupq_n_f32(0.0);
        let mut acc5 = vdupq_n_f32(0.0);
        let mut acc6 = vdupq_n_f32(0.0);
        let mut acc7 = vdupq_n_f32(0.0);

        for g in 0..n_groups {
            let g_base = g * 32;
            let mut msk = 0u32;
            for j in 0..32 {
                if *mid_ptr.add(g_base + j) > 0.0 {
                    msk |= 1u32 << j;
                }
            }
            if msk == 0 {
                continue;
            }
            let mut grp0 = vdupq_n_f32(0.0);
            let mut grp1 = vdupq_n_f32(0.0);
            let mut grp2 = vdupq_n_f32(0.0);
            let mut grp3 = vdupq_n_f32(0.0);
            let mut grp4 = vdupq_n_f32(0.0);
            let mut grp5 = vdupq_n_f32(0.0);
            let mut grp6 = vdupq_n_f32(0.0);
            let mut grp7 = vdupq_n_f32(0.0);

            while msk != 0 {
                let bit = msk.trailing_zeros() as usize;
                msk &= msk - 1;
                let k = g_base + bit;
                let mv = vdupq_n_f32(*mid_ptr.add(k));
                let wp = w2_w_ptr.add(k * half_hidden + (c0 >> 1));

                let raw = vld1q_u8(wp);
                let lo = vandq_u8(raw, mask_0f);
                let hi = vshrq_n_u8::<4>(raw);
                let i01 = vqtbl1q_s8(lut, vzip1q_u8(lo, hi));
                let i23 = vqtbl1q_s8(lut, vzip2q_u8(lo, hi));

                let s16_0 = vmovl_s8(vget_low_s8(i01));
                let s16_1 = vmovl_high_s8(i01);
                let s16_2 = vmovl_s8(vget_low_s8(i23));
                let s16_3 = vmovl_high_s8(i23);

                grp0 = vfmaq_f32(grp0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16_0))), mv);
                grp1 = vfmaq_f32(grp1, vcvtq_f32_s32(vmovl_high_s16(s16_0)), mv);
                grp2 = vfmaq_f32(grp2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16_1))), mv);
                grp3 = vfmaq_f32(grp3, vcvtq_f32_s32(vmovl_high_s16(s16_1)), mv);
                grp4 = vfmaq_f32(grp4, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16_2))), mv);
                grp5 = vfmaq_f32(grp5, vcvtq_f32_s32(vmovl_high_s16(s16_2)), mv);
                grp6 = vfmaq_f32(grp6, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16_3))), mv);
                grp7 = vfmaq_f32(grp7, vcvtq_f32_s32(vmovl_high_s16(s16_3)), mv);
            }

            let sp = w2_s_ptr.add(g * hidden + c0);
            let mut sc_buf = [0.0f32; 32];
            for j in 0..32 {
                sc_buf[j] = 0.5 * lut_sc[*sp.add(j) as usize];
            }
            acc0 = vfmaq_f32(acc0, grp0, vld1q_f32(sc_buf.as_ptr()));
            acc1 = vfmaq_f32(acc1, grp1, vld1q_f32(sc_buf.as_ptr().add(4)));
            acc2 = vfmaq_f32(acc2, grp2, vld1q_f32(sc_buf.as_ptr().add(8)));
            acc3 = vfmaq_f32(acc3, grp3, vld1q_f32(sc_buf.as_ptr().add(12)));
            acc4 = vfmaq_f32(acc4, grp4, vld1q_f32(sc_buf.as_ptr().add(16)));
            acc5 = vfmaq_f32(acc5, grp5, vld1q_f32(sc_buf.as_ptr().add(20)));
            acc6 = vfmaq_f32(acc6, grp6, vld1q_f32(sc_buf.as_ptr().add(24)));
            acc7 = vfmaq_f32(acc7, grp7, vld1q_f32(sc_buf.as_ptr().add(28)));
        }

        let dst = out_ptr.add(c0);
        vst1q_f32(dst, acc0);
        vst1q_f32(dst.add(4), acc1);
        vst1q_f32(dst.add(8), acc2);
        vst1q_f32(dst.add(12), acc3);
        vst1q_f32(dst.add(16), acc4);
        vst1q_f32(dst.add(20), acc5);
        vst1q_f32(dst.add(24), acc6);
        vst1q_f32(dst.add(28), acc7);
        c0 += 32;
    }

    if c0 < h_end {
        w2_nm_cols_scalar(w2_w_ptr, w2_s_ptr, hidden, inter, c0, h_end, mid_ptr, out_ptr);
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_w2_mxfp4_neuron_major_chunk(
    slab: &[u8],
    hdr: &ExpertSlabHeader,
    hidden: usize,
    inter: usize,
    h_begin: usize,
    h_end: usize,
    mid_f32_ptrs: &[*const f32; 16],
    m: usize,
    out_ptrs: &[*mut f32; 16],
    simd: CpuSimdTier,
) {
    let w2_w_ptr = unsafe { slab.as_ptr().add(hdr.w2_weight_offset as usize) };
    let w2_s_ptr = unsafe { slab.as_ptr().add(hdr.w2_scale_offset as usize) };

    for t in 0..m {
        let mid_ptr = mid_f32_ptrs[t];
        let out_ptr = out_ptrs[t];
        #[cfg(target_arch = "x86_64")]
        {
            if simd == CpuSimdTier::Avx512Vnni {
                unsafe {
                    w2_nm_tile_avx512(w2_w_ptr, w2_s_ptr, hidden, inter, h_begin, h_end, mid_ptr, out_ptr);
                }
                continue;
            }
            if simd == CpuSimdTier::Avx2 {
                unsafe {
                    w2_nm_tile_avx2(w2_w_ptr, w2_s_ptr, hidden, inter, h_begin, h_end, mid_ptr, out_ptr);
                }
                continue;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if simd == CpuSimdTier::Neon {
                unsafe {
                    w2_nm_tile_neon(w2_w_ptr, w2_s_ptr, hidden, inter, h_begin, h_end, mid_ptr, out_ptr);
                }
                continue;
            }
        }
        let _ = simd;
        unsafe {
            w2_nm_cols_scalar(w2_w_ptr, w2_s_ptr, hidden, inter, h_begin, h_end, mid_ptr, out_ptr);
        }
    }
}

/// Shared state for a single dispatched phase across worker threads.
struct DispatchState {
    func: Option<fn(usize, usize)>,
    ctx_ptr: usize,
    total_tasks: usize,
    next_task: AtomicUsize,
    done_workers: AtomicUsize,
    gen: AtomicUsize,
    active_step: AtomicBool,
    sleeping_workers: AtomicUsize,
    shutdown: AtomicBool,
    n_workers: usize,
    mutex: Mutex<usize>,
    cv: Condvar,
}

/// Persistent low-latency CPU worker pool for NVFP4 & MXFP4 MoE misses.
pub struct CpuMoePool {
    state: Arc<DispatchState>,
    handles: Vec<JoinHandle<()>>,
    pub n_threads: usize,
    pub simd: CpuSimdTier,
    pub use_avx2: bool,
    x_q8: Vec<Q8Row16>,
    mid_q8_buf: Vec<i8>,
    mid_sc_buf: Vec<f32>,
    mid_f32_buf: Vec<f32>,
}

/// Pins the current thread to a distinct physical core on Windows (`logical = core_idx * 2`),
/// avoiding SMT sibling collisions and leaving physical core 0 free for the OS / GPU driver.
#[cfg(windows)]
fn pin_thread_to_physical_core(core_idx: usize) {
    extern "system" {
        fn GetCurrentThread() -> isize;
        fn SetThreadAffinityMask(h_thread: isize, dw_thread_affinity_mask: usize) -> usize;
    }
    let bit = core_idx * 2;
    if bit < (usize::BITS as usize) {
        unsafe {
            let _ = SetThreadAffinityMask(GetCurrentThread(), 1usize << bit);
        }
    }
}

#[cfg(not(windows))]
fn pin_thread_to_physical_core(_core_idx: usize) {}

impl CpuMoePool {
    pub fn new(requested_threads: Option<usize>) -> Self {
        let logical = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8);
        let phys = (logical / 2).max(2);
        let default_n = phys.saturating_sub(1).clamp(4, 16);
        let n_threads = requested_threads.unwrap_or(default_n).clamp(1, 32);
        let n_workers = n_threads.saturating_sub(1);
        let simd = CpuSimdTier::detect();
        let use_avx2 = simd != CpuSimdTier::Scalar;

        let state = Arc::new(DispatchState {
            func: None,
            ctx_ptr: 0,
            total_tasks: 0,
            next_task: AtomicUsize::new(0),
            done_workers: AtomicUsize::new(0),
            gen: AtomicUsize::new(0),
            active_step: AtomicBool::new(false),
            sleeping_workers: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            n_workers,
            mutex: Mutex::new(0),
            cv: Condvar::new(),
        });

        let pin_ok = std::env::var("SMALLTIDE_CPU_PIN")
            .map(|v| !matches!(v.trim(), "0" | "false" | "off"))
            .unwrap_or(true)
            && n_threads < phys;
        // Physical-core offset for worker pinning (default 2 = coordinator on 1).
        // SMALLTIDE_CPU_PIN_OFFSET=7 pinnt auf CCD 1 (3900XT: Cores 7..11 + Koordinator via
        // Seperat-Env unten) — Experiment für Single-CCD-Lokalität; Default unverändert.
        let pin_offset: usize = std::env::var("SMALLTIDE_CPU_PIN_OFFSET")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(2);

        let mut handles = Vec::with_capacity(n_workers);
        for wi in 0..n_workers {
            let st = Arc::clone(&state);
            let target_core = wi + pin_offset;
            handles.push(thread::spawn(move || {
                if pin_ok {
                    pin_thread_to_physical_core(target_core);
                }
                let mut seen_gen = 0usize;
                loop {
                    let mut got = false;
                    let mut spins = 0u32;
                    loop {
                        let cur = st.gen.load(Ordering::Acquire);
                        if cur != seen_gen {
                            seen_gen = cur;
                            got = true;
                            break;
                        }
                        if st.shutdown.load(Ordering::Acquire) {
                            return;
                        }
                        // P1.1 (AVX2-CPU-Reductions): always count spins, even during active_step.
                        // Previously active_step suppressed the counter so workers burned 100% CPU
                        // across the full 29-layer token step while waiting for GPU work.
                        spins += 1;
                        if spins > 1000 {
                            break;
                        }
                        std::hint::spin_loop();
                    }
                    if !got {
                        st.sleeping_workers.fetch_add(1, Ordering::SeqCst);
                        let cur = st.gen.load(Ordering::SeqCst);
                        if cur != seen_gen {
                            st.sleeping_workers.fetch_sub(1, Ordering::SeqCst);
                            seen_gen = cur;
                        } else {
                            let mut guard = st.mutex.lock().unwrap();
                            // Park during idle AND during active_step gaps between layers;
                            // run_parallel() notifies on gen bump, timeout bounds wake latency.
                            while st.gen.load(Ordering::Acquire) == seen_gen
                                && !st.shutdown.load(Ordering::Acquire)
                            {
                                if st.active_step.load(Ordering::Acquire) {
                                    // Active-step gaps between layers: bounded 1 ms wait keeps
                                    // wake latency low without reintroducing the spin burn.
                                    let (g, _) = st.cv.wait_timeout(guard, std::time::Duration::from_millis(1)).unwrap();
                                    guard = g;
                                } else {
                                    // Idle between tokens/requests: park indefinitely; woken by
                                    // begin_active_step()/run_parallel() notify_all or shutdown.
                                    guard = st.cv.wait(guard).unwrap();
                                }
                                if st.gen.load(Ordering::Acquire) != seen_gen || st.shutdown.load(Ordering::Acquire) {
                                    break;
                                }
                            }
                            drop(guard);
                            st.sleeping_workers.fetch_sub(1, Ordering::SeqCst);
                            if st.shutdown.load(Ordering::Acquire) {
                                return;
                            }
                            let cur2 = st.gen.load(Ordering::Acquire);
                            if cur2 == seen_gen {
                                continue;
                            }
                            seen_gen = cur2;
                        }
                    }
                    if st.shutdown.load(Ordering::Acquire) {
                        return;
                    }

                    let func = st.func.unwrap();
                    let ctx = st.ctx_ptr;
                    let total = st.total_tasks;
                    loop {
                        let idx = st.next_task.fetch_add(1, Ordering::Relaxed);
                        if idx >= total {
                            break;
                        }
                        func(ctx, idx);
                    }
                    st.done_workers.fetch_add(1, Ordering::Release);
                }
            }));
        }

        Self {
            state,
            handles,
            n_threads,
            simd,
            use_avx2,
            x_q8: Vec::new(),
            mid_q8_buf: Vec::new(),
            mid_sc_buf: Vec::new(),
            mid_f32_buf: Vec::new(),
        }
    }

    fn run_parallel(&mut self, total_tasks: usize, ctx_ptr: usize, func: fn(usize, usize)) {
        if total_tasks == 0 {
            return;
        }
        if self.state.n_workers == 0 || total_tasks == 1 {
            for idx in 0..total_tasks {
                func(ctx_ptr, idx);
            }
            return;
        }

        let st_mut = unsafe { &mut *(Arc::as_ptr(&self.state) as *mut DispatchState) };
        st_mut.func = Some(func);
        st_mut.ctx_ptr = ctx_ptr;
        st_mut.total_tasks = total_tasks;
        st_mut.next_task.store(0, Ordering::Relaxed);
        st_mut.done_workers.store(0, Ordering::Relaxed);

        let next_gen = self.state.gen.load(Ordering::Relaxed) + 1;
        self.state.gen.store(next_gen, Ordering::SeqCst);
        if self.state.sleeping_workers.load(Ordering::SeqCst) > 0 {
            let mut g = self.state.mutex.lock().unwrap();
            *g = next_gen;
            self.state.cv.notify_all();
        }

        loop {
            let idx = self.state.next_task.fetch_add(1, Ordering::Relaxed);
            if idx >= total_tasks {
                break;
            }
            func(ctx_ptr, idx);
        }

        let expected = self.state.n_workers;
        while self.state.done_workers.load(Ordering::Acquire) < expected {
            std::hint::spin_loop();
        }
    }

    /// Wakes all worker threads into zero-lock spin mode for an active forward pass.
    pub fn begin_active_step(&self) {
        self.state.active_step.store(true, Ordering::SeqCst);
        if self.state.sleeping_workers.load(Ordering::SeqCst) > 0 {
            let _g = self.state.mutex.lock().unwrap();
            self.state.cv.notify_all();
        }
    }

    /// Lets worker threads park after brief spin when no forward pass is active (0% idle CPU).
    pub fn end_active_step(&self) {
        self.state.active_step.store(false, Ordering::Release);
    }

    /// Executes `jobs` directly from GPU-quantized `(x_q8_ptr, x_scales_ptr)` in mapped coherent
    /// host memory (zero CPU `x` quantization!) and writes outputs straight to `out_ptr`.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_prequantized(
        &mut self,
        x_q8_ptr: *const i8,
        x_scales_ptr: *const f32,
        hidden: usize,
        inter: usize,
        jobs: &[CpuExpertJob],
        out_ptr: *mut f32,
    ) {
        if jobs.is_empty() {
            return;
        }
        let mut stack_off = [0usize; 80];
        let mut heap_off: Vec<usize> = Vec::new();
        let job_mid_row_off: &[usize] = if jobs.len() <= 80 {
            let mut total_mid_rows = 0usize;
            for (i, j) in jobs.iter().enumerate() {
                stack_off[i] = total_mid_rows;
                total_mid_rows += j.n_rows;
            }
            let _ = total_mid_rows;
            &stack_off[..jobs.len()]
        } else {
            heap_off.reserve(jobs.len());
            let mut total_mid_rows = 0usize;
            for j in jobs {
                heap_off.push(total_mid_rows);
                total_mid_rows += j.n_rows;
            }
            &heap_off
        };
        let total_mid_rows: usize = jobs.iter().map(|j| j.n_rows).sum();
        let n_blk_i = inter / 16;
        let need_q8 = total_mid_rows * inter;
        let need_sc = total_mid_rows * n_blk_i;
        let mut any_nm_w2 = false;
        let mut any_q8_w2 = false;
        for j in jobs {
            if j.slab_len >= 64 {
                let hdr_sl = unsafe { std::slice::from_raw_parts(j.slab_ptr as *const u8, 32) };
                let tag = u32::from_le_bytes(hdr_sl[24..28].try_into().unwrap());
                let flag0 = u32::from_le_bytes(hdr_sl[28..32].try_into().unwrap());
                if tag == 4 && flag0 == MXFP4_W2_NEURON_MAJOR_FLAG {
                    any_nm_w2 = true;
                } else {
                    any_q8_w2 = true;
                }
            } else {
                any_q8_w2 = true;
            }
        }
        if any_nm_w2 && self.mid_f32_buf.len() < need_q8 {
            self.mid_f32_buf.resize(need_q8, 0.0);
        }
        if any_q8_w2 {
            if self.mid_q8_buf.len() < need_q8 {
                self.mid_q8_buf.resize(need_q8, 0);
            }
            if self.mid_sc_buf.len() < need_sc {
                self.mid_sc_buf.resize(need_sc, 0.0);
            }
        }
        let simd = self.simd;
        let n_blk_h = hidden / 16;

        // Phase 1: W1/W13 + Activation + inline Q8Row16 (or exact FP32 for Neuron-Major W2!)
        const W13_TILE: usize = 64;
        let w13_tiles_per_job = inter.div_ceil(W13_TILE);
        let w13_total_tasks = jobs.len() * w13_tiles_per_job;

        struct W13RawCtx {
            jobs_ptr: *const CpuExpertJob,
            mid_off_ptr: *const usize,
            x_q8_ptr: *const i8,
            x_scales_ptr: *const f32,
            mid_q8_ptr: *mut i8,
            mid_sc_ptr: *mut f32,
            mid_f32_ptr: *mut f32,
            hidden: usize,
            n_blk_h: usize,
            inter: usize,
            n_blk_i: usize,
            tiles_per_job: usize,
            simd: CpuSimdTier,
        }
        let w13_ctx = W13RawCtx {
            jobs_ptr: jobs.as_ptr(),
            mid_off_ptr: job_mid_row_off.as_ptr(),
            x_q8_ptr,
            x_scales_ptr,
            mid_q8_ptr: self.mid_q8_buf.as_mut_ptr(),
            mid_sc_ptr: self.mid_sc_buf.as_mut_ptr(),
            mid_f32_ptr: self.mid_f32_buf.as_mut_ptr(),
            hidden,
            n_blk_h,
            inter,
            n_blk_i,
            tiles_per_job: w13_tiles_per_job,
            simd,
        };
        fn run_w13_raw(ctx_ptr: usize, task_idx: usize) {
            unsafe {
                let c = &*(ctx_ptr as *const W13RawCtx);
                let job_i = task_idx / c.tiles_per_job;
                let tile_i = task_idx % c.tiles_per_job;
                let job = &*c.jobs_ptr.add(job_i);
                let j_begin = tile_i * W13_TILE;
                let j_end = (j_begin + W13_TILE).min(c.inter);
                let slab = std::slice::from_raw_parts(job.slab_ptr as *const u8, job.slab_len);
                let hdr = &*(slab.as_ptr() as *const ExpertSlabHeader);
                let m = job.n_rows;
                let mid_row0 = *c.mid_off_ptr.add(job_i);
                let is_nm = hdr.dtype_tag == 4 && hdr._reserved[0] == MXFP4_W2_NEURON_MAJOR_FLAG;
                let mut xq_ptrs = [std::ptr::null::<i8>(); 16];
                let mut xs_ptrs = [std::ptr::null::<f32>(); 16];
                let mut mq_ptrs = [std::ptr::null_mut::<i8>(); 16];
                let mut ms_ptrs = [std::ptr::null_mut::<f32>(); 16];
                let mut mf_ptrs = [std::ptr::null_mut::<f32>(); 16];
                for t in 0..m {
                    let r = job.row_indices[t] as usize;
                    xq_ptrs[t] = c.x_q8_ptr.add(r * c.hidden);
                    xs_ptrs[t] = c.x_scales_ptr.add(r * c.n_blk_h);
                    if is_nm {
                        mf_ptrs[t] = c.mid_f32_ptr.add((mid_row0 + t) * c.inter);
                    } else {
                        mq_ptrs[t] = c.mid_q8_ptr.add((mid_row0 + t) * c.inter);
                        ms_ptrs[t] = c.mid_sc_ptr.add((mid_row0 + t) * c.n_blk_i);
                    }
                }
                compute_w13_chunk_q8(
                    slab,
                    hdr,
                    c.hidden,
                    j_begin,
                    j_end,
                    &xq_ptrs,
                    &xs_ptrs,
                    m,
                    &mq_ptrs,
                    &ms_ptrs,
                    &mf_ptrs,
                    c.simd,
                );
            }
        }
        self.run_parallel(w13_total_tasks, &w13_ctx as *const W13RawCtx as usize, run_w13_raw);

        // Phase 2: W2 (128-column tiles!) straight into mapped `out_ptr`!
        const W2_TILE: usize = 128;
        let w2_tiles_per_job = hidden.div_ceil(W2_TILE);
        let w2_total_tasks = jobs.len() * w2_tiles_per_job;

        struct W2RawCtx {
            jobs_ptr: *const CpuExpertJob,
            mid_off_ptr: *const usize,
            mid_q8_ptr: *const i8,
            mid_sc_ptr: *const f32,
            mid_f32_ptr: *const f32,
            out_buf_ptr: *mut f32,
            hidden: usize,
            inter: usize,
            n_blk_i: usize,
            tiles_per_job: usize,
            simd: CpuSimdTier,
        }
        let w2_ctx = W2RawCtx {
            jobs_ptr: jobs.as_ptr(),
            mid_off_ptr: job_mid_row_off.as_ptr(),
            mid_q8_ptr: self.mid_q8_buf.as_ptr(),
            mid_sc_ptr: self.mid_sc_buf.as_ptr(),
            mid_f32_ptr: self.mid_f32_buf.as_ptr(),
            out_buf_ptr: out_ptr,
            hidden,
            inter,
            n_blk_i,
            tiles_per_job: w2_tiles_per_job,
            simd,
        };
        fn run_w2_raw(ctx_ptr: usize, task_idx: usize) {
            unsafe {
                let c = &*(ctx_ptr as *const W2RawCtx);
                let job_i = task_idx / c.tiles_per_job;
                let tile_i = task_idx % c.tiles_per_job;
                let job = &*c.jobs_ptr.add(job_i);
                let h_begin = tile_i * W2_TILE;
                let h_end = (h_begin + W2_TILE).min(c.hidden);
                let slab = std::slice::from_raw_parts(job.slab_ptr as *const u8, job.slab_len);
                let hdr = &*(slab.as_ptr() as *const ExpertSlabHeader);
                let m = job.n_rows;
                let mid_row0 = *c.mid_off_ptr.add(job_i);
                let mut out_ptrs = [std::ptr::null_mut::<f32>(); 16];
                for t in 0..m {
                    out_ptrs[t] = c.out_buf_ptr.add((job.out_indices[t] as usize) * c.hidden);
                }
                if hdr.dtype_tag == 4 && hdr._reserved[0] == MXFP4_W2_NEURON_MAJOR_FLAG {
                    let mut mf_ptrs = [std::ptr::null::<f32>(); 16];
                    for t in 0..m {
                        mf_ptrs[t] = c.mid_f32_ptr.add((mid_row0 + t) * c.inter);
                    }
                    compute_w2_mxfp4_neuron_major_chunk(
                        slab,
                        hdr,
                        c.hidden,
                        c.inter,
                        h_begin,
                        h_end,
                        &mf_ptrs,
                        m,
                        &out_ptrs,
                        c.simd,
                    );
                } else {
                    let mut xq_ptrs = [std::ptr::null::<i8>(); 16];
                    let mut xs_ptrs = [std::ptr::null::<f32>(); 16];
                    for t in 0..m {
                        xq_ptrs[t] = c.mid_q8_ptr.add((mid_row0 + t) * c.inter);
                        xs_ptrs[t] = c.mid_sc_ptr.add((mid_row0 + t) * c.n_blk_i);
                    }
                    compute_w2_chunk_raw(
                        slab,
                        hdr,
                        c.inter,
                        h_begin,
                        h_end,
                        &xq_ptrs,
                        &xs_ptrs,
                        m,
                        &out_ptrs,
                        c.simd,
                    );
                }
            }
        }
        self.run_parallel(w2_total_tasks, &w2_ctx as *const W2RawCtx as usize, run_w2_raw);
    }

    /// Quantizes ONLY active rows referenced by `jobs` (in parallel across the AVX pool!),
    /// executes all `jobs`, and multiplies each output row `out_buf[m * hidden ..]` by
    /// `out_weights[m]`.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_batch_weighted(
        &mut self,
        x_f32: &[f32],
        batch_rows: usize,
        hidden: usize,
        inter: usize,
        jobs: &[CpuExpertJob],
        out_weights: &[f32],
        out_buf: &mut [f32],
    ) {
        if jobs.is_empty() || batch_rows == 0 {
            return;
        }
        let n_blk_h = hidden / 16;
        let mut active_rows = Vec::with_capacity(batch_rows.min(jobs.len() * 10));
        let mut seen = vec![false; batch_rows];
        for j in jobs {
            for t in 0..j.n_rows {
                let r = j.row_indices[t] as usize;
                if r < batch_rows && !seen[r] {
                    seen[r] = true;
                    active_rows.push(r as u16);
                }
            }
        }
        let mut flat_q8 = vec![0i8; batch_rows * hidden];
        let mut flat_sc = vec![0.0f32; batch_rows * n_blk_h];

        struct QuantCtx {
            active_ptr: *const u16,
            x_ptr: *const f32,
            q8_ptr: *mut i8,
            sc_ptr: *mut f32,
            hidden: usize,
            n_blk_h: usize,
        }
        let qctx = QuantCtx {
            active_ptr: active_rows.as_ptr(),
            x_ptr: x_f32.as_ptr(),
            q8_ptr: flat_q8.as_mut_ptr(),
            sc_ptr: flat_sc.as_mut_ptr(),
            hidden,
            n_blk_h,
        };
        fn run_quant(ctx_ptr: usize, idx: usize) {
            unsafe {
                let c = &*(ctx_ptr as *const QuantCtx);
                let r = *c.active_ptr.add(idx) as usize;
                let x = std::slice::from_raw_parts(c.x_ptr.add(r * c.hidden), c.hidden);
                let q8 = std::slice::from_raw_parts_mut(c.q8_ptr.add(r * c.hidden), c.hidden);
                let sc = std::slice::from_raw_parts_mut(c.sc_ptr.add(r * c.n_blk_h), c.n_blk_h);
                Q8Row16::quantize_into(x, q8, sc);
            }
        }
        self.run_parallel(active_rows.len(), &qctx as *const QuantCtx as usize, run_quant);

        self.execute_prequantized(
            flat_q8.as_ptr(),
            flat_sc.as_ptr(),
            hidden,
            inter,
            jobs,
            out_buf.as_mut_ptr(),
        );

        let n_out = out_weights.len();
        struct ScaleCtx {
            out_ptr: *mut f32,
            wt_ptr: *const f32,
            hidden: usize,
        }
        let sctx = ScaleCtx {
            out_ptr: out_buf.as_mut_ptr(),
            wt_ptr: out_weights.as_ptr(),
            hidden,
        };
        fn run_scale(ctx_ptr: usize, idx: usize) {
            unsafe {
                let c = &*(ctx_ptr as *const ScaleCtx);
                let w = *c.wt_ptr.add(idx);
                let row = std::slice::from_raw_parts_mut(c.out_ptr.add(idx * c.hidden), c.hidden);
                for v in row.iter_mut() {
                    *v *= w;
                }
            }
        }
        self.run_parallel(n_out, &sctx as *const ScaleCtx as usize, run_scale);
    }

    /// Quantizes `x_f32` on CPU and executes `jobs`, writing results into `out_buf`.
    pub fn execute_batch(
        &mut self,
        x_f32: &[f32],
        batch_rows: usize,
        hidden: usize,
        inter: usize,
        jobs: &[CpuExpertJob],
        out_buf: &mut [f32],
    ) {
        if jobs.is_empty() || batch_rows == 0 {
            return;
        }
        let n_blk_h = hidden / 16;
        if self.x_q8.len() < batch_rows {
            self.x_q8.resize_with(batch_rows, || Q8Row16 {
                q8: vec![0i8; hidden],
                scales: vec![0.0f32; n_blk_h],
            });
        }
        let mut flat_q8 = vec![0i8; batch_rows * hidden];
        let mut flat_sc = vec![0.0f32; batch_rows * n_blk_h];
        for r in 0..batch_rows {
            Q8Row16::quantize_into(
                &x_f32[r * hidden..(r + 1) * hidden],
                &mut flat_q8[r * hidden..(r + 1) * hidden],
                &mut flat_sc[r * n_blk_h..(r + 1) * n_blk_h],
            );
        }
        self.execute_prequantized(
            flat_q8.as_ptr(),
            flat_sc.as_ptr(),
            hidden,
            inter,
            jobs,
            out_buf.as_mut_ptr(),
        );
    }
}

impl Drop for CpuMoePool {
    fn drop(&mut self) {
        self.state.active_step.store(false, Ordering::Release);
        self.state.shutdown.store(true, Ordering::SeqCst);
        {
            let mut g = self.state.mutex.lock().unwrap();
            *g = g.wrapping_add(1);
        }
        self.state.cv.notify_all();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

struct CoordShared {
    target_seq: AtomicU64,
    completed_seq: AtomicU64,
    layer_begin: AtomicUsize,
    layer_end: AtomicUsize,
    shutdown: AtomicBool,
    sleeping: AtomicBool,
    waiter_sleeping: AtomicBool,
    mutex: Mutex<u64>,
    cv: Condvar,
    done_mutex: Mutex<u64>,
    done_cv: Condvar,
}

/// Dedicated background coordinator thread servicing GPU mapped doorbell requests across all
/// MoE layers concurrently with a single `AutoGraph` CUDA/HIP Graph replay.
pub struct DoorbellCoordinator {
    shared: Arc<CoordShared>,
    pool: Arc<Mutex<CpuMoePool>>,
    slab_ptrs: Arc<Vec<AtomicUsize>>,
    ring_host_ptr: usize,
    num_layers: usize,
    num_experts: usize,
    geom: DoorbellGeometry,
    pub n_threads: usize,
    pub simd: CpuSimdTier,
    pub use_avx2: bool,
    handle: Option<JoinHandle<()>>,
}

impl DoorbellCoordinator {
    /// Spawns with Qwen4 default `DoorbellGeometry::qwen4()`.
    #[allow(clippy::too_many_arguments)]
    pub fn spawn(
        ring_host_ptr: usize,
        slab_ptrs: Vec<usize>,
        num_layers: usize,
        num_experts: usize,
        hidden: usize,
        inter: usize,
        slab_bytes: usize,
        requested_threads: Option<usize>,
    ) -> Self {
        Self::spawn_with_geom(
            ring_host_ptr,
            slab_ptrs,
            num_layers,
            num_experts,
            hidden,
            inter,
            slab_bytes,
            DoorbellGeometry::qwen4(),
            requested_threads,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn spawn_with_geom(
        ring_host_ptr: usize,
        slab_ptrs: Vec<usize>,
        num_layers: usize,
        num_experts: usize,
        hidden: usize,
        inter: usize,
        slab_bytes: usize,
        geom: DoorbellGeometry,
        requested_threads: Option<usize>,
    ) -> Self {
        let pool_raw = CpuMoePool::new(requested_threads);
        let n_threads = pool_raw.n_threads;
        let simd = pool_raw.simd;
        let use_avx2 = pool_raw.use_avx2;
        let pool_shared = Arc::new(Mutex::new(pool_raw));
        let pool_bg = Arc::clone(&pool_shared);
        let slab_ptrs_shared: Arc<Vec<AtomicUsize>> =
            Arc::new(slab_ptrs.into_iter().map(AtomicUsize::new).collect());
        let slab_ptrs_bg = Arc::clone(&slab_ptrs_shared);

        let shared = Arc::new(CoordShared {
            target_seq: AtomicU64::new(0),
            completed_seq: AtomicU64::new(0),
            layer_begin: AtomicUsize::new(0),
            layer_end: AtomicUsize::new(num_layers),
            shutdown: AtomicBool::new(false),
            sleeping: AtomicBool::new(false),
            waiter_sleeping: AtomicBool::new(false),
            mutex: Mutex::new(0),
            cv: Condvar::new(),
            done_mutex: Mutex::new(0),
            done_cv: Condvar::new(),
        });
        let st = Arc::clone(&shared);
        let pin_coord = std::env::var("SMALLTIDE_CPU_PIN")
            .map(|v| !matches!(v.trim(), "0" | "false" | "off"))
            .unwrap_or(true);
        let handle = thread::spawn(move || {
            if pin_coord {
                // Coordinator pin offset mirrors worker offset env (default core 1).
                let coord_core: usize = std::env::var("SMALLTIDE_CPU_PIN_OFFSET")
                    .ok()
                    .and_then(|v| v.trim().parse().ok())
                    .map(|off: usize| off.saturating_sub(1))
                    .unwrap_or(1);
                pin_thread_to_physical_core(coord_core);
            }
            let mut seen_seq = 0u64;
            let mut jobs: Vec<CpuExpertJob> = Vec::with_capacity(geom.max_pairs);
            let mut job_eids: Vec<usize> = Vec::with_capacity(geom.max_pairs);
            let prof_on = std::env::var("SMALLTIDE_DOORBELL_PROF")
                .map(|v| v.trim() == "1")
                .unwrap_or(false);
            loop {
                let mut cur_seq = st.target_seq.load(Ordering::Acquire);
                if cur_seq == seen_seq {
                    let mut spins = 0u32;
                    while cur_seq == seen_seq && spins < 50_000 {
                        if st.shutdown.load(Ordering::Acquire) {
                            return;
                        }
                        std::hint::spin_loop();
                        spins += 1;
                        cur_seq = st.target_seq.load(Ordering::Acquire);
                    }
                }
                if cur_seq == seen_seq {
                    st.sleeping.store(true, Ordering::SeqCst);
                    cur_seq = st.target_seq.load(Ordering::SeqCst);
                    if cur_seq == seen_seq {
                        let mut g = st.mutex.lock().unwrap();
                        while st.target_seq.load(Ordering::Acquire) == seen_seq
                            && !st.shutdown.load(Ordering::Acquire)
                        {
                            g = st.cv.wait(g).unwrap();
                        }
                        drop(g);
                        cur_seq = st.target_seq.load(Ordering::Acquire);
                    }
                    st.sleeping.store(false, Ordering::Release);
                    if st.shutdown.load(Ordering::Acquire) {
                        return;
                    }
                }
                if st.shutdown.load(Ordering::Acquire) {
                    return;
                }
                seen_seq = cur_seq;

                let t_step0 = std::time::Instant::now();
                let mut wait_ns = 0u64;
                let mut cpu_ns = 0u64;
                let mut step_pairs = 0usize;
                let mut step_jobs = 0usize;

                let l_beg = st.layer_begin.load(Ordering::Acquire).min(num_layers);
                let l_end = st.layer_end.load(Ordering::Acquire).min(num_layers);
                let mut pool = pool_bg.lock().unwrap();
                pool.begin_active_step();
                for layer in l_beg..l_end {
                    let t_w0 = if prof_on { Some(std::time::Instant::now()) } else { None };
                    let slot_base = ring_host_ptr + geom.header_bytes + layer * geom.layer_stride;
                    let req_ptr = unsafe { &*((slot_base + geom.off_req_seq) as *const AtomicU64) };
                    // Coordinator wait: short spin, then yield (avoids burning a full core
                    // across the ~10ms GPU wait per token step; only 1 thread but ~4% CPU).
                    let mut wait_spins = 0u32;
                    while req_ptr.load(Ordering::Acquire) < cur_seq {
                        if st.shutdown.load(Ordering::Acquire) {
                            pool.end_active_step();
                            return;
                        }
                        if wait_spins < 2000 {
                            std::hint::spin_loop();
                            wait_spins += 1;
                        } else {
                            std::thread::yield_now();
                        }
                    }
                    if let Some(tw) = t_w0 {
                        wait_ns += tw.elapsed().as_nanos() as u64;
                    }

                    let miss_cnt = unsafe {
                        (*((slot_base + geom.off_miss_cnt) as *const AtomicU32)).load(Ordering::Acquire)
                    } as usize;
                    if miss_cnt == 0 {
                        continue;
                    }
                    let t_c0 = if prof_on { Some(std::time::Instant::now()) } else { None };

                    jobs.clear();
                    job_eids.clear();
                    let ids_ptr = (slot_base + geom.off_ids) as *const u16;
                    let miss_ptr = (slot_base + geom.off_miss_pair) as *const u16;
                    let mc = miss_cnt.min(geom.max_pairs);
                    let top_k = geom.top_k;
                    for m in 0..mc {
                        let pair = unsafe { std::ptr::read_volatile(miss_ptr.add(m)) } as usize;
                        let r = pair / top_k;
                        let e = unsafe { std::ptr::read_volatile(ids_ptr.add(pair)) } as usize;
                        if e >= num_experts {
                            continue;
                        }
                        if let Some(ji) = job_eids.iter().position(|&id| id == e) {
                            let j = &mut jobs[ji];
                            if j.n_rows < 16 {
                                let idx = j.n_rows;
                                j.row_indices[idx] = r as u16;
                                j.dst_slots[idx] = pair as u16;
                                j.out_indices[idx] = m as u16;
                                j.n_rows += 1;
                            }
                        } else {
                            let slab_ptr = slab_ptrs_bg[layer * num_experts + e].load(Ordering::Acquire);
                            if slab_ptr == 0 {
                                continue;
                            }
                            let mut j = CpuExpertJob {
                                slab_ptr,
                                slab_len: slab_bytes,
                                row_indices: [0; 16],
                                dst_slots: [0; 16],
                                out_indices: [0; 16],
                                n_rows: 1,
                            };
                            j.row_indices[0] = r as u16;
                            j.dst_slots[0] = pair as u16;
                            j.out_indices[0] = m as u16;
                            jobs.push(j);
                            job_eids.push(e);
                        }
                    }

                    let x_q8_ptr = (slot_base + geom.off_x_q8) as *const i8;
                    let x_sc_ptr = (slot_base + geom.off_x_scales) as *const f32;
                    let out_ptr = (slot_base + geom.off_out_f32) as *mut f32;
                    pool.execute_prequantized(x_q8_ptr, x_sc_ptr, hidden, inter, &jobs, out_ptr);

                    let done_ptr = unsafe { &*((slot_base + geom.off_done_seq) as *const AtomicU64) };
                    done_ptr.store(cur_seq, Ordering::Release);
                    if let Some(tc) = t_c0 {
                        cpu_ns += tc.elapsed().as_nanos() as u64;
                        step_pairs += mc;
                        step_jobs += jobs.len();
                    }
                }
                pool.end_active_step();
                drop(pool);
                st.completed_seq.store(cur_seq, Ordering::SeqCst);
                if st.waiter_sleeping.load(Ordering::SeqCst) {
                    let mut dg = st.done_mutex.lock().unwrap();
                    *dg = cur_seq;
                    st.done_cv.notify_one();
                }
                if prof_on && (cur_seq <= 5 || cur_seq % 16 == 0) {
                    eprintln!(
                        "[doorbell-prof] seq={} total={:.2}ms (wait_gpu={:.2}ms cpu_moe={:.2}ms) pairs={} uniq_exp={} ({:.1} us/exp)",
                        cur_seq,
                        t_step0.elapsed().as_secs_f64() * 1e3,
                        wait_ns as f64 * 1e-6,
                        cpu_ns as f64 * 1e-6,
                        step_pairs,
                        step_jobs,
                        if step_jobs > 0 { (cpu_ns as f64 * 1e-3) / step_jobs as f64 } else { 0.0 },
                    );
                }
            }
        });

        Self {
            shared,
            pool: pool_shared,
            slab_ptrs: slab_ptrs_shared,
            ring_host_ptr,
            num_layers,
            num_experts,
            geom,
            n_threads,
            simd,
            use_avx2,
            handle: Some(handle),
        }
    }

    /// Updates a `(layer, expert)` Tier-1 RAM slab pointer lock-free.
    #[inline]
    pub fn update_slab_ptr(&self, layer: usize, exp: usize, ptr: usize) {
        let idx = layer * self.num_experts + exp;
        if let Some(slot) = self.slab_ptrs.get(idx) {
            slot.store(ptr, Ordering::Release);
        }
    }

    /// Runs a lossless CPU prefill expert batch on the shared already-pinned AVX pool.
    #[allow(clippy::too_many_arguments)]
    pub fn run_prefill_batch_weighted(
        &self,
        x_f32: &[f32],
        batch_rows: usize,
        hidden: usize,
        inter: usize,
        jobs: &[CpuExpertJob],
        out_weights: &[f32],
        out_buf: &mut [f32],
    ) {
        let mut pool = self.pool.lock().unwrap();
        pool.begin_active_step();
        pool.execute_batch_weighted(x_f32, batch_rows, hidden, inter, jobs, out_weights, out_buf);
        pool.end_active_step();
    }

    /// Writes `step_seq` into the mapped ring's 64-byte global header and arms the coordinator
    /// across all `0..num_layers`.
    #[inline]
    pub fn arm_step(&self, step_seq: u64) {
        self.arm_step_range(step_seq, 0, self.num_layers);
    }

    /// Writes `step_seq` into the mapped ring's 64-byte global header and arms the coordinator
    /// across `layer_begin..layer_end` (e.g. `0..28` trunk MoE vs `28..29` MTP MoE).
    #[inline]
    pub fn arm_step_range(&self, step_seq: u64, layer_begin: usize, layer_end: usize) {
        let hdr_seq = unsafe { &*(self.ring_host_ptr as *const AtomicU64) };
        hdr_seq.store(step_seq, Ordering::Release);
        self.shared.layer_begin.store(layer_begin, Ordering::Release);
        self.shared.layer_end.store(layer_end, Ordering::Release);
        self.shared.target_seq.store(step_seq, Ordering::SeqCst);
        if self.shared.sleeping.load(Ordering::SeqCst) {
            let mut g = self.shared.mutex.lock().unwrap();
            *g = step_seq;
            self.shared.cv.notify_one();
        }
    }

    /// Waits for the coordinator to finish servicing all layers of `step_seq`.
    #[inline]
    pub fn wait_step_done(&self, step_seq: u64) {
        if self.shared.completed_seq.load(Ordering::Acquire) >= step_seq {
            return;
        }
        self.shared.waiter_sleeping.store(true, Ordering::SeqCst);
        if self.shared.completed_seq.load(Ordering::SeqCst) < step_seq {
            let mut dg = self.shared.done_mutex.lock().unwrap();
            while self.shared.completed_seq.load(Ordering::Acquire) < step_seq
                && !self.shared.shutdown.load(Ordering::Acquire)
            {
                dg = self.shared.done_cv.wait(dg).unwrap();
            }
            drop(dg);
        }
        self.shared.waiter_sleeping.store(false, Ordering::Release);
    }
}

impl Drop for DoorbellCoordinator {
    fn drop(&mut self) {
        for l in 0..self.num_layers {
            let slot_base =
                self.ring_host_ptr + self.geom.header_bytes + l * self.geom.layer_stride;
            let abort_ptr =
                unsafe { &*((slot_base + self.geom.off_abort) as *const AtomicU32) };
            abort_ptr.store(1, Ordering::Release);
        }
        self.shared.shutdown.store(true, Ordering::SeqCst);
        {
            let mut g = self.shared.mutex.lock().unwrap();
            *g = g.wrapping_add(1);
        }
        self.shared.cv.notify_all();
        {
            let mut dg = self.shared.done_mutex.lock().unwrap();
            *dg = dg.wrapping_add(1);
        }
        self.shared.done_cv.notify_all();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use smalltide_io::stide_pack::ExpertSlabLayout;

    fn decode_e2m1_ref(nibble: u8) -> f32 {
        (E2M1_X2_I8[(nibble & 0x0F) as usize] as f32) * 0.5
    }

    fn dot_nvfp4_f32_ref(x: &[f32], w_row: &[u8], s_row: &[u8]) -> f32 {
        let mut acc = 0.0f32;
        for b in 0..(x.len() / 16) {
            let sc = decode_fp8_e4m3fn(s_row[b]);
            let mut sub = 0.0f32;
            for i in 0..8 {
                let byte = w_row[b * 8 + i];
                sub += decode_e2m1_ref(byte & 0x0F) * x[b * 16 + 2 * i];
                sub += decode_e2m1_ref(byte >> 4) * x[b * 16 + 2 * i + 1];
            }
            acc += sub * sc;
        }
        acc
    }

    fn dot_mxfp4_f32_ref(x: &[f32], w_row: &[u8], s_row: &[u8]) -> f32 {
        let mut acc = 0.0f32;
        for b in 0..(x.len() / 32) {
            let sc = decode_ue8m0(s_row[b]);
            let mut sub = 0.0f32;
            for i in 0..16 {
                let byte = w_row[b * 16 + i];
                sub += decode_e2m1_ref(byte & 0x0F) * x[b * 32 + 2 * i];
                sub += decode_e2m1_ref(byte >> 4) * x[b * 32 + 2 * i + 1];
            }
            acc += sub * sc;
        }
        acc
    }

    #[test]
    fn test_cpu_nvfp4_expert_matches_f32_reference() {
        let hidden = 2048usize;
        let inter = 512usize;
        let layout = ExpertSlabLayout::for_nvfp4(hidden, inter);
        let mut slab = vec![0u8; layout.aligned_slab_bytes];
        let hdr = ExpertSlabHeader {
            w13_outer_scale: 0.042,
            w2_outer_scale: 0.031,
            w13_weight_offset: layout.w13_weight_offset as u32,
            w13_scale_offset: layout.w13_scale_offset as u32,
            w2_weight_offset: layout.w2_weight_offset as u32,
            w2_scale_offset: layout.w2_scale_offset as u32,
            dtype_tag: 0,
            _reserved: [0.037f32.to_bits(), 1, 0, 0, 0, 0, 0, 0, 0],
        };
        unsafe {
            std::ptr::write(slab.as_mut_ptr() as *mut ExpertSlabHeader, hdr);
        }

        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let mut next_u8 = || -> u8 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (rng >> 56) as u8
        };
        for b in &mut slab[layout.w13_weight_offset..layout.w13_weight_offset + layout.w13_weight_bytes] {
            *b = next_u8();
        }
        for b in &mut slab[layout.w13_scale_offset..layout.w13_scale_offset + layout.w13_scale_bytes] {
            *b = 0x28 + (next_u8() % 24);
        }
        for b in &mut slab[layout.w2_weight_offset..layout.w2_weight_offset + layout.w2_weight_bytes] {
            *b = next_u8();
        }
        for b in &mut slab[layout.w2_scale_offset..layout.w2_scale_offset + layout.w2_scale_bytes] {
            *b = 0x28 + (next_u8() % 24);
        }

        let batch_rows = 4usize;
        let mut x = vec![0.0f32; batch_rows * hidden];
        for v in &mut x {
            *v = ((next_u8() as f32) / 127.5) - 1.0;
        }

        let mut pool = CpuMoePool::new(None);
        let mut job = CpuExpertJob {
            slab_ptr: slab.as_ptr() as usize,
            slab_len: slab.len(),
            row_indices: [0; 16],
            dst_slots: [0; 16],
            out_indices: [0; 16],
            n_rows: batch_rows,
        };
        for r in 0..batch_rows {
            job.row_indices[r] = r as u16;
            job.out_indices[r] = r as u16;
        }
        let mut out_cpu = vec![0.0f32; batch_rows * hidden];
        pool.execute_batch(&x, batch_rows, hidden, inter, &[job], &mut out_cpu);

        let w13_w = &slab[layout.w13_weight_offset..];
        let w13_s = &slab[layout.w13_scale_offset..];
        let w2_w = &slab[layout.w2_weight_offset..];
        let w2_s = &slab[layout.w2_scale_offset..];
        let w3_outer = f32::from_bits(hdr._reserved[0]);
        for r in 0..batch_rows {
            let xr = &x[r * hidden..(r + 1) * hidden];
            let mut mid = vec![0.0f32; inter];
            for j in 0..inter {
                let g = dot_nvfp4_f32_ref(
                    xr,
                    &w13_w[(2 * j) * (hidden / 2)..(2 * j + 1) * (hidden / 2)],
                    &w13_s[(2 * j) * (hidden / 16)..(2 * j + 1) * (hidden / 16)],
                ) * hdr.w13_outer_scale;
                let u = dot_nvfp4_f32_ref(
                    xr,
                    &w13_w[(2 * j + 1) * (hidden / 2)..(2 * j + 2) * (hidden / 2)],
                    &w13_s[(2 * j + 1) * (hidden / 16)..(2 * j + 2) * (hidden / 16)],
                ) * w3_outer;
                mid[j] = silu_f32(g) * u;
            }
            let mut dot_num = 0.0f64;
            let mut n_ref = 0.0f64;
            let mut n_cpu = 0.0f64;
            for h in 0..hidden {
                let ref_v = dot_nvfp4_f32_ref(
                    &mid,
                    &w2_w[h * (inter / 2)..(h + 1) * (inter / 2)],
                    &w2_s[h * (inter / 16)..(h + 1) * (inter / 16)],
                ) * hdr.w2_outer_scale;
                let cpu_v = out_cpu[r * hidden + h];
                dot_num += (ref_v as f64) * (cpu_v as f64);
                n_ref += (ref_v as f64) * (ref_v as f64);
                n_cpu += (cpu_v as f64) * (cpu_v as f64);
            }
            let cos = dot_num / (n_ref.sqrt() * n_cpu.sqrt());
            assert!(cos > 0.9995, "row {r} ({}) cosine similarity too low: {cos}", pool.simd.label());
        }
    }

    #[test]
    fn test_cpu_mxfp4_clamped_relu2_matches_f32_reference() {
        // Exact NemoChonk-Nano-95B latent routed expert geometry: `768 -> 4096 -> 768`, UE8M0 block-32 scales.
        let hidden = 768usize;
        let inter = 4096usize;
        let layout = ExpertSlabLayout::for_mxfp4_two_mat(hidden, inter);
        let mut slab = vec![0u8; layout.aligned_slab_bytes];
        let hdr = ExpertSlabHeader {
            w13_outer_scale: 1.0,
            w2_outer_scale: 1.0,
            w13_weight_offset: layout.w13_weight_offset as u32,
            w13_scale_offset: layout.w13_scale_offset as u32,
            w2_weight_offset: layout.w2_weight_offset as u32,
            w2_scale_offset: layout.w2_scale_offset as u32,
            dtype_tag: 4,
            _reserved: [0; 9],
        };
        unsafe {
            std::ptr::write(slab.as_mut_ptr() as *mut ExpertSlabHeader, hdr);
        }

        let mut rng = 0xCAFE_BABE_1357_2468u64;
        let mut next_u8 = || -> u8 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (rng >> 56) as u8
        };
        for b in &mut slab[layout.w13_weight_offset..layout.w13_weight_offset + layout.w13_weight_bytes] {
            *b = next_u8();
        }
        // Checkpoint UE8M0 scales live in `[77, 123]`; use `[118, 123]` (~2^-9..2^-4).
        for b in &mut slab[layout.w13_scale_offset..layout.w13_scale_offset + layout.w13_scale_bytes] {
            *b = 118 + (next_u8() % 6);
        }
        for b in &mut slab[layout.w2_weight_offset..layout.w2_weight_offset + layout.w2_weight_bytes] {
            *b = next_u8();
        }
        for b in &mut slab[layout.w2_scale_offset..layout.w2_scale_offset + layout.w2_scale_bytes] {
            *b = 118 + (next_u8() % 6);
        }

        let batch_rows = 4usize;
        let mut x = vec![0.0f32; batch_rows * hidden];
        for v in &mut x {
            *v = ((next_u8() as f32) / 127.5) - 1.0;
        }

        let mut pool = CpuMoePool::new(None);
        let mut job = CpuExpertJob {
            slab_ptr: slab.as_ptr() as usize,
            slab_len: slab.len(),
            row_indices: [0; 16],
            dst_slots: [0; 16],
            out_indices: [0; 16],
            n_rows: batch_rows,
        };
        for r in 0..batch_rows {
            job.row_indices[r] = r as u16;
            job.out_indices[r] = r as u16;
        }
        let mut out_cpu = vec![0.0f32; batch_rows * hidden];
        pool.execute_batch(&x, batch_rows, hidden, inter, &[job], &mut out_cpu);

        let w1_w = &slab[layout.w13_weight_offset..];
        let w1_s = &slab[layout.w13_scale_offset..];
        let w2_w = &slab[layout.w2_weight_offset..];
        let w2_s = &slab[layout.w2_scale_offset..];
        for r in 0..batch_rows {
            let xr = &x[r * hidden..(r + 1) * hidden];
            let mut mid = vec![0.0f32; inter];
            for j in 0..inter {
                let pre = dot_mxfp4_f32_ref(
                    xr,
                    &w1_w[j * (hidden / 2)..(j + 1) * (hidden / 2)],
                    &w1_s[j * (hidden / 32)..(j + 1) * (hidden / 32)],
                );
                mid[j] = clamped_relu2_16_f32(pre);
            }
            let mut dot_num = 0.0f64;
            let mut n_ref = 0.0f64;
            let mut n_cpu = 0.0f64;
            for h in 0..hidden {
                let ref_v = dot_mxfp4_f32_ref(
                    &mid,
                    &w2_w[h * (inter / 2)..(h + 1) * (inter / 2)],
                    &w2_s[h * (inter / 32)..(h + 1) * (inter / 32)],
                );
                let cpu_v = out_cpu[r * hidden + h];
                dot_num += (ref_v as f64) * (cpu_v as f64);
                n_ref += (ref_v as f64) * (ref_v as f64);
                n_cpu += (cpu_v as f64) * (cpu_v as f64);
            }
            let cos = dot_num / (n_ref.sqrt() * n_cpu.sqrt());
            assert!(
                cos > 0.9995,
                "MXFP4 row {r} ({}) cosine similarity too low: {cos}",
                pool.simd.label()
            );
        }

        // Throughput benchmark on 16 unique NemoChonk (768, 4096) MXFP4 slabs.
        let slabs: Vec<Vec<u8>> = (0..16).map(|_| slab.clone()).collect();
        let jobs: Vec<CpuExpertJob> = slabs
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let mut j = CpuExpertJob {
                    slab_ptr: s.as_ptr() as usize,
                    slab_len: s.len(),
                    row_indices: [0; 16],
                    dst_slots: [0; 16],
                    out_indices: [0; 16],
                    n_rows: 1,
                };
                j.row_indices[0] = 0;
                j.out_indices[0] = i as u16;
                j
            })
            .collect();
        let mut out_bench = vec![0.0f32; 16 * hidden];
        let q8 = vec![1i8; hidden];
        let sc = vec![0.01f32; hidden / 16];
        pool.begin_active_step();
        pool.execute_prequantized(q8.as_ptr(), sc.as_ptr(), hidden, inter, &jobs, out_bench.as_mut_ptr());
        let t0 = std::time::Instant::now();
        for _ in 0..8 {
            pool.execute_prequantized(q8.as_ptr(), sc.as_ptr(), hidden, inter, &jobs, out_bench.as_mut_ptr());
        }
        let us_per_exp = t0.elapsed().as_secs_f64() * 1e6 / 128.0;
        pool.end_active_step();
        eprintln!(
            "[cpu-moe-mxfp4-bench] simd={} threads={} m=1: {:.1} us/expert ({:.1} GB/s effective)",
            pool.simd.label(),
            pool.n_threads,
            us_per_exp,
            (layout.aligned_slab_bytes as f64 / 1e9) / (us_per_exp * 1e-6),
        );
    }

    #[test]
    fn test_fast_tanh_f32_error_bound() {
        let mut max_err = 0.0f32;
        let mut max_relu_err = 0.0f32;
        let mut i = 0u32;
        while i <= 200_000 {
            let u = (i as f32) * (6.0f32 / 200_000.0f32);
            let err = (super::fast_tanh_f32(u) - (u as f64).tanh() as f32).abs();
            if err > max_err { max_err = err; }
            let x = (i as f32) * (200.0f32 / 200_000.0f32);
            let u16 = x * (1.0 / 16.0);
            let ref_v = (16.0f64 * (u16 as f64).tanh()).max(0.0);
            let ref_v = ref_v * ref_v;
            let got = super::clamped_relu2_16_f32(x) as f64;
            let relu_err = (got - ref_v).abs() as f32;
            if relu_err > max_relu_err { max_relu_err = relu_err; }
            i += 1;
        }
        assert!(super::fast_tanh_f32(f32::NAN).is_nan(), "NaN must propagate");
        eprintln!("[fast-tanh] max_tanh_abs_err={max_err} max_clamped_relu2_abs_err={max_relu_err}");
        assert!(max_err < 1.5e-4, "tanh approx error too large: {max_err}");
        assert!(max_relu_err < 0.08, "clamped_relu2 approx error too large: {max_relu_err}");
    }

    #[test]
    fn test_cpu_mxfp4_clamped_relu2_neuron_major_w2_matches_f32_and_bench() {
        use smalltide_io::stide_pack::transpose_mxfp4_w2_neuron_major;

        // Exact Mistral 5 Nano (`NemoChonk`) geometry: `768 -> 4096 -> 768`, ~86.14% ClampedReLU² sparsity.
        let hidden = 768usize;
        let inter = 4096usize;
        let layout = ExpertSlabLayout::for_mxfp4_two_mat(hidden, inter);
        assert_eq!(layout.aligned_slab_bytes, 3_346_432);

        let mut slab_v0 = vec![0u8; layout.aligned_slab_bytes];
        let hdr_v0 = ExpertSlabHeader {
            w13_outer_scale: 1.0,
            w2_outer_scale: 1.0,
            w13_weight_offset: layout.w13_weight_offset as u32,
            w13_scale_offset: layout.w13_scale_offset as u32,
            w2_weight_offset: layout.w2_weight_offset as u32,
            w2_scale_offset: layout.w2_scale_offset as u32,
            dtype_tag: 4,
            _reserved: [0; 9],
        };
        unsafe {
            std::ptr::write(slab_v0.as_mut_ptr() as *mut ExpertSlabHeader, hdr_v0);
        }

        let mut rng = 0xD1B5_4A32_D192_ED03u64;
        let mut next_u8 = || -> u8 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((rng >> 32) ^ (rng >> 56)) as u8
        };

        // Construct positive inputs + scattered ~13.86% positive W1 rows (~86.14% ClampedReLU² sparsity)
        // across all 128 UE8M0 groups so active neurons are realistically distributed across 0..4096.
        let batch_rows = 4usize;
        let mut x = vec![0.0f32; batch_rows * hidden];
        for v in &mut x {
            *v = 0.05 + (next_u8() as f32) * (0.45 / 255.0);
        }

        for ir in 0..inter {
            let active_prob = ((ir as u64).wrapping_mul(2654435761) >> 16) % 10000 < 1386;
            let w_row = &mut slab_v0[layout.w13_weight_offset + ir * (hidden / 2)
                ..layout.w13_weight_offset + (ir + 1) * (hidden / 2)];
            for b in w_row.iter_mut() {
                let raw = next_u8();
                if active_prob {
                    // Bias ~62% of nibbles positive so dot product > 0 with natural token variance
                    let lo = if (raw & 3) != 0 { raw & 7 } else { 8 | (raw & 3) };
                    let hi = if ((raw >> 4) & 3) != 0 { (raw >> 4) & 7 } else { 8 | ((raw >> 4) & 3) };
                    *b = lo | (hi << 4);
                } else {
                    // Bias nibbles negative so pre-activation <= 0 -> ClampedReLU² == 0.0
                    let lo = 8 | (1 + (raw & 3));
                    let hi = 8 | (1 + ((raw >> 4) & 3));
                    *b = lo | (hi << 4);
                }
            }
            let s_row = &mut slab_v0[layout.w13_scale_offset + ir * (hidden / 32)
                ..layout.w13_scale_offset + (ir + 1) * (hidden / 32)];
            for sb in s_row.iter_mut() {
                *sb = 120 + (next_u8() % 5);
            }
        }

        for b in &mut slab_v0[layout.w2_weight_offset..layout.w2_weight_offset + layout.w2_weight_bytes] {
            *b = next_u8();
        }
        // Include e=77 (2^-50) UE8M0 scales on dedicated output rows (0 and 17) to verify exact subnormal-safe decode!
        for hr in 0..hidden {
            for g in 0..(inter / 32) {
                slab_v0[layout.w2_scale_offset + hr * (inter / 32) + g] = if hr == 0 || hr == 17 {
                    77
                } else {
                    118 + (next_u8() % 6)
                };
            }
        }

        // Build Neuron-Major v1 slab (`_reserved[0] = 1`) from identical weights & scales!
        let mut slab_v1 = slab_v0.clone();
        let mut hdr_v1 = hdr_v0;
        hdr_v1._reserved[0] = MXFP4_W2_NEURON_MAJOR_FLAG;
        unsafe {
            std::ptr::write(slab_v1.as_mut_ptr() as *mut ExpertSlabHeader, hdr_v1);
        }
        {
            let w2_orig = &slab_v0[layout.w2_weight_offset..layout.w2_weight_offset + layout.w2_weight_bytes];
            let s2_orig = &slab_v0[layout.w2_scale_offset..layout.w2_scale_offset + layout.w2_scale_bytes];
            let (w2_dst, s2_dst) = slab_v1[layout.w2_weight_offset..]
                .split_at_mut(layout.w2_scale_offset - layout.w2_weight_offset);
            transpose_mxfp4_w2_neuron_major(
                w2_orig,
                s2_orig,
                hidden,
                inter,
                &mut w2_dst[..layout.w2_weight_bytes],
                &mut s2_dst[..layout.w2_scale_bytes],
            );
        }
        assert_eq!(u32::from_le_bytes(slab_v1[28..32].try_into().unwrap()), 1);

        let mut pool = CpuMoePool::new(None);
        let make_job = |ptr: usize| {
            let mut j = CpuExpertJob {
                slab_ptr: ptr,
                slab_len: layout.aligned_slab_bytes,
                row_indices: [0; 16],
                dst_slots: [0; 16],
                out_indices: [0; 16],
                n_rows: batch_rows,
            };
            for r in 0..batch_rows {
                j.row_indices[r] = r as u16;
                j.out_indices[r] = r as u16;
            }
            j
        };

        let mut out_v0 = vec![0.0f32; batch_rows * hidden];
        let mut out_v1 = vec![0.0f32; batch_rows * hidden];
        pool.execute_batch(&x, batch_rows, hidden, inter, &[make_job(slab_v0.as_ptr() as usize)], &mut out_v0);
        pool.execute_batch(&x, batch_rows, hidden, inter, &[make_job(slab_v1.as_ptr() as usize)], &mut out_v1);

        let w1_w = &slab_v0[layout.w13_weight_offset..];
        let w1_s = &slab_v0[layout.w13_scale_offset..];
        let w2_w = &slab_v0[layout.w2_weight_offset..];
        let w2_s = &slab_v0[layout.w2_scale_offset..];

        let mut total_zero = 0usize;
        for r in 0..batch_rows {
            let xr = &x[r * hidden..(r + 1) * hidden];
            let mut mid = vec![0.0f32; inter];
            for j in 0..inter {
                let pre = dot_mxfp4_f32_ref(
                    xr,
                    &w1_w[j * (hidden / 2)..(j + 1) * (hidden / 2)],
                    &w1_s[j * (hidden / 32)..(j + 1) * (hidden / 32)],
                );
                let act = clamped_relu2_16_f32(pre);
                if act == 0.0 {
                    total_zero += 1;
                }
                mid[j] = act;
            }

            // Also verify direct AVX-512 / AVX2 / Scalar W2 on identical `mid` match FP32 to < 1e-5 rel (`cos > 0.99999999`)!
            let mut direct_simd = vec![0.0f32; hidden];
            let mut direct_avx2 = vec![0.0f32; hidden];
            let mut direct_scalar = vec![0.0f32; hidden];
            let mut mf_ptrs = [std::ptr::null::<f32>(); 16];
            mf_ptrs[0] = mid.as_ptr();
            let mut op_simd = [std::ptr::null_mut::<f32>(); 16];
            op_simd[0] = direct_simd.as_mut_ptr();
            let mut op_avx2 = [std::ptr::null_mut::<f32>(); 16];
            op_avx2[0] = direct_avx2.as_mut_ptr();
            let mut op_scal = [std::ptr::null_mut::<f32>(); 16];
            op_scal[0] = direct_scalar.as_mut_ptr();
            compute_w2_mxfp4_neuron_major_chunk(&slab_v1, &hdr_v1, hidden, inter, 0, hidden, &mf_ptrs, 1, &op_simd, pool.simd);
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                compute_w2_mxfp4_neuron_major_chunk(&slab_v1, &hdr_v1, hidden, inter, 0, hidden, &mf_ptrs, 1, &op_avx2, CpuSimdTier::Avx2);
            } else {
                direct_avx2.copy_from_slice(&direct_simd);
            }
            #[cfg(not(target_arch = "x86_64"))]
            direct_avx2.copy_from_slice(&direct_simd);
            compute_w2_mxfp4_neuron_major_chunk(&slab_v1, &hdr_v1, hidden, inter, 0, hidden, &mf_ptrs, 1, &op_scal, CpuSimdTier::Scalar);

            let mut dot_num = 0.0f64;
            let mut n_ref = 0.0f64;
            let mut n_v1 = 0.0f64;
            let mut dot_simd = 0.0f64;
            let mut n_simd = 0.0f64;
            let mut dot_avx2 = 0.0f64;
            let mut n_avx2 = 0.0f64;
            let mut max_w2_err = 0.0f32;
            for h in 0..hidden {
                let ref_v = dot_mxfp4_f32_ref(
                    &mid,
                    &w2_w[h * (inter / 2)..(h + 1) * (inter / 2)],
                    &w2_s[h * (inter / 32)..(h + 1) * (inter / 32)],
                );
                let err_simd = (direct_simd[h] - ref_v).abs();
                let err_avx2 = (direct_avx2[h] - ref_v).abs();
                let err_scal = (direct_scalar[h] - ref_v).abs();
                max_w2_err = max_w2_err.max(err_simd).max(err_avx2).max(err_scal);

                dot_simd += (ref_v as f64) * (direct_simd[h] as f64);
                n_simd += (direct_simd[h] as f64) * (direct_simd[h] as f64);
                dot_avx2 += (ref_v as f64) * (direct_avx2[h] as f64);
                n_avx2 += (direct_avx2[h] as f64) * (direct_avx2[h] as f64);

                let v1_val = out_v1[r * hidden + h];
                dot_num += (ref_v as f64) * (v1_val as f64);
                n_ref += (ref_v as f64) * (ref_v as f64);
                n_v1 += (v1_val as f64) * (v1_val as f64);
            }
            let ref_rms = ((n_ref / (hidden as f64)).sqrt() as f32).max(1e-6);
            let cos_simd = dot_simd / (n_ref.sqrt() * n_simd.sqrt());
            let cos_avx2 = dot_avx2 / (n_ref.sqrt() * n_avx2.sqrt());
            assert!(
                max_w2_err / ref_rms < 1e-5 && cos_simd > 0.99999999 && cos_avx2 > 0.99999999,
                "direct Neuron-Major W2 err/rms={} cos_simd={cos_simd} cos_avx2={cos_avx2}",
                max_w2_err / ref_rms
            );
            // Verify e=77 (2^-50) rows did not flush to zero!
            assert!(direct_simd[0].abs() > 0.0 && ((direct_simd[0] - direct_scalar[0]).abs() / direct_scalar[0].abs()) < 1e-5);
            assert!(direct_avx2[0].abs() > 0.0 && ((direct_avx2[0] - direct_scalar[0]).abs() / direct_scalar[0].abs()) < 1e-5);
            assert!(direct_simd[17].abs() > 0.0 && ((direct_simd[17] - direct_scalar[17]).abs() / direct_scalar[17].abs()) < 1e-5);

            let cos = dot_num / (n_ref.sqrt() * n_v1.sqrt());
            assert!(
                cos > 0.9998,
                "Neuron-Major MXFP4 row {r} ({}) cosine similarity too low: {cos}",
                pool.simd.label()
            );
        }
        let sparsity_pct = 100.0 * (total_zero as f64) / ((batch_rows * inter) as f64);
        assert!(sparsity_pct > 80.0 && sparsity_pct < 92.0, "unexpected test sparsity {sparsity_pct:.2}%");

        // Benchmark 16 unique NemoChonk (768, 4096) slabs at ~86.14% sparsity: v0 (row-major) vs v1 (neuron-major)!
        let slabs_v0: Vec<Vec<u8>> = (0..16).map(|_| slab_v0.clone()).collect();
        let slabs_v1: Vec<Vec<u8>> = (0..16).map(|_| slab_v1.clone()).collect();
        let make_jobs = |slabs: &[Vec<u8>]| -> Vec<CpuExpertJob> {
            slabs
                .iter()
                .enumerate()
                .map(|(i, s)| {
                    let mut j = CpuExpertJob {
                        slab_ptr: s.as_ptr() as usize,
                        slab_len: s.len(),
                        row_indices: [0; 16],
                        dst_slots: [0; 16],
                        out_indices: [0; 16],
                        n_rows: 1,
                    };
                    j.row_indices[0] = 0;
                    j.out_indices[0] = i as u16;
                    j
                })
                .collect()
        };
        let jobs_v0 = make_jobs(&slabs_v0);
        let jobs_v1 = make_jobs(&slabs_v1);
        let q_row = Q8Row16::quantize(&x[..hidden]);
        let mut out_bench = vec![0.0f32; 16 * hidden];

        pool.begin_active_step();
        for _ in 0..3 {
            pool.execute_prequantized(q_row.q8.as_ptr(), q_row.scales.as_ptr(), hidden, inter, &jobs_v0, out_bench.as_mut_ptr());
        }
        let iters = 24usize;
        let t_v0 = std::time::Instant::now();
        for _ in 0..iters {
            pool.execute_prequantized(q_row.q8.as_ptr(), q_row.scales.as_ptr(), hidden, inter, &jobs_v0, out_bench.as_mut_ptr());
        }
        let us_v0 = t_v0.elapsed().as_secs_f64() * 1e6 / ((16 * iters) as f64);

        for _ in 0..3 {
            pool.execute_prequantized(q_row.q8.as_ptr(), q_row.scales.as_ptr(), hidden, inter, &jobs_v1, out_bench.as_mut_ptr());
        }
        let t_v1 = std::time::Instant::now();
        for _ in 0..iters {
            pool.execute_prequantized(q_row.q8.as_ptr(), q_row.scales.as_ptr(), hidden, inter, &jobs_v1, out_bench.as_mut_ptr());
        }
        let us_v1 = t_v1.elapsed().as_secs_f64() * 1e6 / ((16 * iters) as f64);
        pool.end_active_step();

        eprintln!(
            "[cpu-moe-mxfp4-sparse-bench] simd={} threads={} sparsity={:.2}% m=1 | v0_row_major={:.1} us/exp ({:.1} GB/s) -> v1_neuron_major={:.1} us/exp ({:.1} GB/s equiv) | speedup={:.2}x",
            pool.simd.label(),
            pool.n_threads,
            sparsity_pct,
            us_v0,
            (layout.aligned_slab_bytes as f64 / 1e9) / (us_v0 * 1e-6),
            us_v1,
            (layout.aligned_slab_bytes as f64 / 1e9) / (us_v1 * 1e-6),
            us_v0 / us_v1.max(1e-6),
        );

        // P0.2 cold-DRAM ring: 96 unique slabs (~306 MiB) > 4.7x 64 MiB L3 on 3900XT.
        // Rotates through the ring so no slab repeats within 6 iterations (96/16),
        // preventing L3 residency. Reports the same v1 neuron-major kernel as above.
        let cold_n: usize = std::env::var("SMALLTIDE_CPU_BENCH_SLABS").ok().and_then(|v| v.parse().ok()).unwrap_or(96);
        let cold_n = cold_n.max(16);
        let slabs_cold: Vec<Vec<u8>> = (0..cold_n).map(|_| slab_v1.clone()).collect();
        let mut jobs_cold: Vec<CpuExpertJob> = slabs_cold.iter().take(16).enumerate().map(|(i,sl)| {
            let mut j = CpuExpertJob { slab_ptr: sl.as_ptr() as usize, slab_len: sl.len(), row_indices: [0;16], dst_slots:[0;16], out_indices:[0;16], n_rows:1 };
            j.row_indices[0]=0; j.out_indices[0]=i as u16; j
        }).collect();
        let mut out_cold = vec![0.0f32; 16 * hidden];
        let cold_iters = 24usize;
        pool.begin_active_step();
        // warmup
        for it in 0..3usize {
            let base = (it * 16) % cold_n;
            for k in 0..16usize { jobs_cold[k].slab_ptr = slabs_cold[(base + k) % cold_n].as_ptr() as usize; jobs_cold[k].slab_len = slabs_cold[(base + k) % cold_n].len(); }
            pool.execute_prequantized(q_row.q8.as_ptr(), q_row.scales.as_ptr(), hidden, inter, &jobs_cold, out_cold.as_mut_ptr());
        }
        let t_cold = std::time::Instant::now();
        for it in 0..cold_iters {
            let base = (it * 16) % cold_n;
            for k in 0..16usize { jobs_cold[k].slab_ptr = slabs_cold[(base + k) % cold_n].as_ptr() as usize; jobs_cold[k].slab_len = slabs_cold[(base + k) % cold_n].len(); }
            pool.execute_prequantized(q_row.q8.as_ptr(), q_row.scales.as_ptr(), hidden, inter, &jobs_cold, out_cold.as_mut_ptr());
        }
        let us_cold = t_cold.elapsed().as_secs_f64() * 1e6 / ((16 * cold_iters) as f64);
        pool.end_active_step();
        eprintln!(
            "[cpu-moe-mxfp4-cold-bench] simd={} threads={} slabs={} ring_mb={:.0} m=1 | v1_neuron_major={:.1} us/exp ({:.1} GB/s) | cold/hot={:.2}x",
            pool.simd.label(),
            pool.n_threads,
            cold_n,
            (cold_n as f64 * layout.aligned_slab_bytes as f64) / (1024.0 * 1024.0),
            us_cold,
            (layout.aligned_slab_bytes as f64 / 1e9) / (us_cold * 1e-6),
            us_cold / us_v1.max(1e-6),
        );
    }
}
