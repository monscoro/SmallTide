//! Pure-Rust multi-threaded CPU NVFP4 MoE expert execution pool (adapted from Basalt's
//! CPU-overlapped miss architecture, MIT).
//!
//! Computes missed NVFP4 MoE experts directly from Tier-1 pinned host RAM slabs in parallel
//! with GPU Pass-1 resident-expert execution, replacing 1.77 MB/expert H2D weight DMA with
//! ~10 KB/expert activation/output exchange (~170x less PCIe traffic).
//!
//! - Uses `q8_16` (`i8` + per-16 `f32` scale) activation quantization with automatic runtime
//!   SIMD dispatch:
//!   - **AVX-512-VNNI** (`avx512f + avx512bw + avx512vnni`): 64 elements/iter (4 NVFP4 blocks),
//!     2 output rows fused (`gate+up` or `2 down rows`) × `M` tokens in ZMM registers via
//!     `_mm512_dpbusd_epi32`.
//!   - **AVX2 + FMA** (`avx2 + fma`): 32 elements/iter (2 NVFP4 blocks), 2 output rows fused
//!     × `M` tokens in YMM registers via `_mm256_sign_epi8` + `_mm256_maddubs_epi16` +
//!     `_mm256_madd_epi16`.
//!   - **Portable scalar** fallback on non-x86_64 or older CPUs.
//! - Groups missed `(row, k)` pairs by unique expert so multi-row verify windows (`rows = 2..8`)
//!   read each expert's weights from RAM only ONCE across all rows routing to that expert.
//! - Uses a lock-free spin-then-park worker pool and dedicated `DoorbellCoordinator` thread so
//!   CUDA/HIP `AutoGraph` captures all 40 layers into ONE graph with zero per-layer host syncs.

use smalltide_io::quant::decode_fp8_e4m3fn;
use smalltide_io::stide_pack::ExpertSlabHeader;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

// Mapped coherent DoorbellRing layout (must match `smalltide_qwen4_doorbell_*` in qwen4_ops.{cuh,hip}!).
// Global header (64 B at offset 0):
//   @0: active_step_seq (u64) — host writes before launching AutoGraph (ZERO kernel arg updates!)
//   @8: active_rows     (u32) — 1..=8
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

/// Detected CPU SIMD tier for NVFP4 matvec kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuSimdTier {
    Avx512Vnni,
    Avx2,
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
        Self::Scalar
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Avx512Vnni => "avx512-vnni",
            Self::Avx2 => "avx2",
            Self::Scalar => "scalar",
        }
    }
}

/// 256-entry lookup table for FP8 E4M3FN block scales.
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

/// Exact `2 * E2M1` signed integer values for each 4-bit NVFP4 nibble `0..16`.
/// (`E2M1`: `{0, 0.5, 1, 1.5, 2, 3, 4, 6}` with sign bit 3).
const E2M1_X2_I8: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// Exact `(2 * E2M1) + 12` unsigned `[0..=24]` lookup table for zero-sign-mask `vpdpbusd`!
/// For any 4-byte activation lane `a`, `vpdpbusd(-12 * sum(a), w + 12, a) == sum(w * a)` bit-exactly!
const E2M1_X2_PLUS12_U8: [u8; 16] = [12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0];

/// Quantized input activation row (`group_size = 16`, matching NVFP4 weight blocks).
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
    /// Raw pointer to the read-only `slab_bytes` NVFP4 slab in Tier-1 RAM.
    pub slab_ptr: usize,
    pub slab_len: usize,
    /// Indices into the batch's quantized `x` rows (`0..batch_rows`, supports prefill chunks up to 65535).
    pub row_indices: [u16; 16],
    /// Destination slot index `r * 8 + k` in `sc.moe_tmp` (matching each entry of `row_indices`).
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

/// Portable scalar dot product of one NVFP4 weight row against `m` quantized `Q8Row16` inputs.
#[allow(clippy::too_many_arguments)]
#[inline]
fn dot_nvfp4_multi_scalar_raw(
    w_packed_row: &[u8],
    w_scales_row: &[u8],
    xq_ptrs: &[*const i8; 16],
    xs_ptrs: &[*const f32; 16],
    m: usize,
    n_blk: usize,
    lut_fp8: &[f32; 256],
    out: &mut [f32; 16],
) {
    for t in 0..m {
        out[t] = 0.0;
    }
    for b in 0..n_blk {
        let ws = lut_fp8[w_scales_row[b] as usize];
        let w8 = &w_packed_row[b * 8..b * 8 + 8];
        let mut w16 = [0i32; 16];
        for i in 0..8 {
            let byte = w8[i];
            w16[2 * i] = E2M1_X2_I8[(byte & 0x0F) as usize] as i32;
            w16[2 * i + 1] = E2M1_X2_I8[(byte >> 4) as usize] as i32;
        }
        let base = b * 16;
        for t in 0..m {
            let xq = unsafe { std::slice::from_raw_parts(xq_ptrs[t].add(base), 16) };
            let xs = unsafe { *xs_ptrs[t].add(b) };
            let mut sum = 0i32;
            for i in 0..16 {
                sum += w16[i] * (xq[i] as i32);
            }
            out[t] += (sum as f32) * (ws * xs);
        }
    }
}

// =================================================================================================
// Clean-room AVX-512-VNNI 64-element (4-block) NVFP4 x Q8Row16 kernels (`vpmovzxbw` + biased `vpdpbusd`)
// Decodes 64 nibbles in 5 instructions with ZERO cross-lane shuffles and ZERO sign masks, using
// `vpdpbusd(-12 * sum(a), w + 12, a) == sum(w * a)` bit-exactly across 4 output rows simultaneously!
// =================================================================================================
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[inline]
unsafe fn decode_4blk_avx512_u8(
    w_packed: *const u8,
    w_scales: *const u8,
    lut_plus12: std::arch::x86_64::__m512i,
    mask_0f_512: std::arch::x86_64::__m512i,
    lane_idx: std::arch::x86_64::__m512i,
    lut_fp8: *const f32,
) -> (std::arch::x86_64::__m512i, std::arch::x86_64::__m512) {
    use std::arch::x86_64::*;
    // 32 packed bytes -> 32 u16 [b_i, 0]; shift left 4 puts (b_i >> 4) in odd bytes; blend odd/even!
    let v_lo = _mm512_cvtepu8_epi16(_mm256_loadu_si256(w_packed as *const __m256i));
    let v_hi = _mm512_slli_epi16(v_lo, 4);
    let merged = _mm512_mask_mov_epi8(v_lo, 0xAAAA_AAAA_AAAA_AAAAu64, v_hi);
    let codes = _mm512_and_si512(merged, mask_0f_512);
    let w_u8 = _mm512_shuffle_epi8(lut_plus12, codes);
    let s4 = _mm_set_ps(
        *lut_fp8.add(*w_scales.add(3) as usize),
        *lut_fp8.add(*w_scales.add(2) as usize),
        *lut_fp8.add(*w_scales.add(1) as usize),
        *lut_fp8.add(*w_scales as usize),
    );
    let ws = _mm512_permutexvar_ps(lane_idx, _mm512_castps128_ps512(s4));
    (w_u8, ws)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn dot4_nvfp4_avx512_const<const M: usize>(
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
    lut_fp8: *const f32,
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
        let w_off = b * 8;
        _mm_prefetch(w0_p.add(w_off + 128) as *const i8, _MM_HINT_T0);
        _mm_prefetch(w1_p.add(w_off + 128) as *const i8, _MM_HINT_T0);
        _mm_prefetch(w2_p.add(w_off + 128) as *const i8, _MM_HINT_T0);
        _mm_prefetch(w3_p.add(w_off + 128) as *const i8, _MM_HINT_T0);

        let (w0, ws0) = decode_4blk_avx512_u8(w0_p.add(w_off), w0_s.add(b), lut_plus12, mask_0f, lane_idx, lut_fp8);
        let (w1, ws1) = decode_4blk_avx512_u8(w1_p.add(w_off), w1_s.add(b), lut_plus12, mask_0f, lane_idx, lut_fp8);
        let (w2, ws2) = decode_4blk_avx512_u8(w2_p.add(w_off), w2_s.add(b), lut_plus12, mask_0f, lane_idx, lut_fp8);
        let (w3, ws3) = decode_4blk_avx512_u8(w3_p.add(w_off), w3_s.add(b), lut_plus12, mask_0f, lane_idx, lut_fp8);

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
unsafe fn dot2_nvfp4_avx512_const<const M: usize>(
    w0_p: *const u8,
    w0_s: *const u8,
    w1_p: *const u8,
    w1_s: *const u8,
    xq_ptrs: &[*const i8; 16],
    xs_ptrs: &[*const f32; 16],
    n_blk: usize,
    lut_fp8: *const f32,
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
        let w_off = b * 8;
        _mm_prefetch(w0_p.add(w_off + 128) as *const i8, _MM_HINT_T0);
        _mm_prefetch(w1_p.add(w_off + 128) as *const i8, _MM_HINT_T0);
        let (w0, ws0) = decode_4blk_avx512_u8(w0_p.add(w_off), w0_s.add(b), lut_plus12, mask_0f, lane_idx, lut_fp8);
        let (w1, ws1) = decode_4blk_avx512_u8(w1_p.add(w_off), w1_s.add(b), lut_plus12, mask_0f, lane_idx, lut_fp8);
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
unsafe fn dot2_nvfp4_avx512_dyn(
    w0_p: *const u8,
    w0_s: *const u8,
    w1_p: *const u8,
    w1_s: *const u8,
    xq_ptrs: &[*const i8; 16],
    xs_ptrs: &[*const f32; 16],
    m: usize,
    n_blk: usize,
    lut_fp8: *const f32,
    out0: &mut [f32; 16],
    out1: &mut [f32; 16],
) {
    match m {
        1 => dot2_nvfp4_avx512_const::<1>(w0_p, w0_s, w1_p, w1_s, xq_ptrs, xs_ptrs, n_blk, lut_fp8, out0, out1),
        2 => dot2_nvfp4_avx512_const::<2>(w0_p, w0_s, w1_p, w1_s, xq_ptrs, xs_ptrs, n_blk, lut_fp8, out0, out1),
        3 => dot2_nvfp4_avx512_const::<3>(w0_p, w0_s, w1_p, w1_s, xq_ptrs, xs_ptrs, n_blk, lut_fp8, out0, out1),
        4 => dot2_nvfp4_avx512_const::<4>(w0_p, w0_s, w1_p, w1_s, xq_ptrs, xs_ptrs, n_blk, lut_fp8, out0, out1),
        5 => dot2_nvfp4_avx512_const::<5>(w0_p, w0_s, w1_p, w1_s, xq_ptrs, xs_ptrs, n_blk, lut_fp8, out0, out1),
        6 => dot2_nvfp4_avx512_const::<6>(w0_p, w0_s, w1_p, w1_s, xq_ptrs, xs_ptrs, n_blk, lut_fp8, out0, out1),
        7 => dot2_nvfp4_avx512_const::<7>(w0_p, w0_s, w1_p, w1_s, xq_ptrs, xs_ptrs, n_blk, lut_fp8, out0, out1),
        8 => dot2_nvfp4_avx512_const::<8>(w0_p, w0_s, w1_p, w1_s, xq_ptrs, xs_ptrs, n_blk, lut_fp8, out0, out1),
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
                let w_off = b * 8;
                let (w0, ws0) = decode_4blk_avx512_u8(w0_p.add(w_off), w0_s.add(b), lut_plus12, mask_0f, lane_idx, lut_fp8);
                let (w1, ws1) = decode_4blk_avx512_u8(w1_p.add(w_off), w1_s.add(b), lut_plus12, mask_0f, lane_idx, lut_fp8);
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
unsafe fn dot4_nvfp4_avx512_dyn(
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
    lut_fp8: *const f32,
    out0: &mut [f32; 16],
    out1: &mut [f32; 16],
    out2: &mut [f32; 16],
    out3: &mut [f32; 16],
) {
    match m {
        1 => dot4_nvfp4_avx512_const::<1>(w0_p, w0_s, w1_p, w1_s, w2_p, w2_s, w3_p, w3_s, xq_ptrs, xs_ptrs, n_blk, lut_fp8, out0, out1, out2, out3),
        2 => dot4_nvfp4_avx512_const::<2>(w0_p, w0_s, w1_p, w1_s, w2_p, w2_s, w3_p, w3_s, xq_ptrs, xs_ptrs, n_blk, lut_fp8, out0, out1, out2, out3),
        3 => dot4_nvfp4_avx512_const::<3>(w0_p, w0_s, w1_p, w1_s, w2_p, w2_s, w3_p, w3_s, xq_ptrs, xs_ptrs, n_blk, lut_fp8, out0, out1, out2, out3),
        4 => dot4_nvfp4_avx512_const::<4>(w0_p, w0_s, w1_p, w1_s, w2_p, w2_s, w3_p, w3_s, xq_ptrs, xs_ptrs, n_blk, lut_fp8, out0, out1, out2, out3),
        _ => {
            dot2_nvfp4_avx512_dyn(w0_p, w0_s, w1_p, w1_s, xq_ptrs, xs_ptrs, m, n_blk, lut_fp8, out0, out1);
            dot2_nvfp4_avx512_dyn(w2_p, w2_s, w3_p, w3_s, xq_ptrs, xs_ptrs, m, n_blk, lut_fp8, out2, out3);
        }
    }
}

// =================================================================================================
// AVX2 + FMA 32-element (2-block) fused 2-row NVFP4 x Q8Row16 kernel (`vpsignb + vpmaddubsw + vpmaddwd`)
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
unsafe fn decode_2blk_avx2(
    w_packed: *const u8,
    w_scales: *const u8,
    lut256: std::arch::x86_64::__m256i,
    mask_0f: std::arch::x86_64::__m128i,
    lut_fp8: *const f32,
) -> (
    std::arch::x86_64::__m256i,
    std::arch::x86_64::__m256i,
    std::arch::x86_64::__m256,
) {
    use std::arch::x86_64::*;
    // 16 packed bytes = 32 nibbles = 2 contiguous 16-element blocks [b, b+1].
    let q = _mm_loadu_si128(w_packed as *const __m128i);
    let lo = _mm_and_si128(q, mask_0f);
    let hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask_0f);
    let b0 = _mm_unpacklo_epi8(lo, hi); // elements 0..15
    let b1 = _mm_unpackhi_epi8(lo, hi); // elements 16..31
    let codes = _mm256_set_m128i(b1, b0);
    let sw = _mm256_shuffle_epi8(lut256, codes);
    let aw = _mm256_abs_epi8(sw);
    let s0 = *lut_fp8.add(*w_scales as usize);
    let s1 = *lut_fp8.add(*w_scales.add(1) as usize);
    let ws = _mm256_set_m128(_mm_set1_ps(s1), _mm_set1_ps(s0));
    (sw, aw, ws)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot2_nvfp4_avx2_const<const M: usize>(
    w0_p: *const u8,
    w0_s: *const u8,
    w1_p: *const u8,
    w1_s: *const u8,
    xq_ptrs: &[*const i8; 16],
    xs_ptrs: &[*const f32; 16],
    n_blk: usize,
    lut_fp8: *const f32,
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
        let (sw0, aw0, ws0) = decode_2blk_avx2(w0_p.add(b * 8), w0_s.add(b), lut256, mask_0f, lut_fp8);
        let (sw1, aw1, ws1) = decode_2blk_avx2(w1_p.add(b * 8), w1_s.add(b), lut256, mask_0f, lut_fp8);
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
unsafe fn dot2_nvfp4_avx2_dyn(
    w0_p: *const u8,
    w0_s: *const u8,
    w1_p: *const u8,
    w1_s: *const u8,
    xq_ptrs: &[*const i8; 16],
    xs_ptrs: &[*const f32; 16],
    m: usize,
    n_blk: usize,
    lut_fp8: *const f32,
    out0: &mut [f32; 16],
    out1: &mut [f32; 16],
) {
    match m {
        1 => dot2_nvfp4_avx2_const::<1>(w0_p, w0_s, w1_p, w1_s, xq_ptrs, xs_ptrs, n_blk, lut_fp8, out0, out1),
        2 => dot2_nvfp4_avx2_const::<2>(w0_p, w0_s, w1_p, w1_s, xq_ptrs, xs_ptrs, n_blk, lut_fp8, out0, out1),
        3 => dot2_nvfp4_avx2_const::<3>(w0_p, w0_s, w1_p, w1_s, xq_ptrs, xs_ptrs, n_blk, lut_fp8, out0, out1),
        4 => dot2_nvfp4_avx2_const::<4>(w0_p, w0_s, w1_p, w1_s, xq_ptrs, xs_ptrs, n_blk, lut_fp8, out0, out1),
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
                let (sw0, aw0, ws0) = decode_2blk_avx2(w0_p.add(b * 8), w0_s.add(b), lut256, mask_0f, lut_fp8);
                let (sw1, aw1, ws1) = decode_2blk_avx2(w1_p.add(b * 8), w1_s.add(b), lut256, mask_0f, lut_fp8);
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

/// Dispatches 2-row NVFP4 x Q8Row16 dot product using the fastest available CPU SIMD tier.
#[allow(clippy::too_many_arguments)]
#[inline]
fn dot2_nvfp4_dispatch(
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
                dot2_nvfp4_avx512_dyn(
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
                dot2_nvfp4_avx2_dyn(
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
    dot_nvfp4_multi_scalar_raw(w0_w, w0_s, xq_ptrs, xs_ptrs, m, n_blk, lut, out0);
    dot_nvfp4_multi_scalar_raw(w1_w, w1_s, xq_ptrs, xs_ptrs, m, n_blk, lut, out1);
}

/// Dispatches 4-row NVFP4 x Q8Row16 dot product using the fastest available CPU SIMD tier.
#[allow(clippy::too_many_arguments)]
#[inline]
fn dot4_nvfp4_dispatch(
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
                dot4_nvfp4_avx512_dyn(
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
    dot2_nvfp4_dispatch(w0_w, w0_s, w1_w, w1_s, xq_ptrs, xs_ptrs, m, n_blk, lut, simd, out0, out1);
    dot2_nvfp4_dispatch(w2_w, w2_s, w3_w, w3_s, xq_ptrs, xs_ptrs, m, n_blk, lut, simd, out2, out3);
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

/// Computes `w13` (`inter_begin..inter_end`, 2 gate+up pairs = 4 rows fused!) + SwiGLU/SiTU and
/// IMMEDIATELY quantizes each 16-element block directly into flat `mid_q8` / `mid_sc` (eliminating
/// the `mid_buf` F32 round-trip and the serial quantization barrier between W13 and W2!).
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
    simd: CpuSimdTier,
) {
    let n_blk = hidden / 16;
    let w_stride = hidden / 2;
    let s_stride = hidden / 16;
    let w13_w = &slab[hdr.w13_weight_offset as usize..];
    let w13_s = &slab[hdr.w13_scale_offset as usize..];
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
            dot4_nvfp4_dispatch(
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

/// Computes `w2` (`h_begin..h_end`, 4 output rows fused!) for one expert across `m` rows.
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
    let s_stride = inter / 16;
    let w2_w = &slab[hdr.w2_weight_offset as usize..];
    let w2_s = &slab[hdr.w2_scale_offset as usize..];
    let w2_outer = hdr.w2_outer_scale;
    let lut = fp8_e4m3_lut();

    let mut v0 = [0.0f32; 16];
    let mut v1 = [0.0f32; 16];
    let mut v2 = [0.0f32; 16];
    let mut v3 = [0.0f32; 16];
    let mut r = h_begin;
    while r + 4 <= h_end {
        dot4_nvfp4_dispatch(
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
        dot2_nvfp4_dispatch(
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
        dot_nvfp4_multi_scalar_raw(
            &w2_w[r * w_stride..(r + 1) * w_stride],
            &w2_s[r * s_stride..(r + 1) * s_stride],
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

/// Persistent low-latency CPU worker pool for NVFP4 MoE misses.
pub struct CpuMoePool {
    state: Arc<DispatchState>,
    handles: Vec<JoinHandle<()>>,
    pub n_threads: usize,
    pub simd: CpuSimdTier,
    pub use_avx2: bool,
    x_q8: Vec<Q8Row16>,
    mid_q8_buf: Vec<i8>,
    mid_sc_buf: Vec<f32>,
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
        // Pin `phys - 1` threads onto distinct physical cores `1..phys`, leaving physical core 0
        // completely free for Windows OS, GPU driver, HTTP server, and the parked main thread!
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

        let mut handles = Vec::with_capacity(n_workers);
        for wi in 0..n_workers {
            let st = Arc::clone(&state);
            let target_core = wi + 2; // core 0 = OS/driver, core 1 = coordinator, cores 2.. = workers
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
                        if !st.active_step.load(Ordering::Relaxed) {
                            spins += 1;
                            if spins > 4000 {
                                break;
                            }
                        }
                        std::hint::spin_loop();
                    }
                    if !got {
                        st.sleeping_workers.fetch_add(1, Ordering::SeqCst);
                        let cur = st.gen.load(Ordering::SeqCst);
                        if cur != seen_gen {
                            st.sleeping_workers.fetch_sub(1, Ordering::SeqCst);
                            seen_gen = cur;
                        } else if st.active_step.load(Ordering::SeqCst) {
                            st.sleeping_workers.fetch_sub(1, Ordering::SeqCst);
                            continue;
                        } else {
                            let mut guard = st.mutex.lock().unwrap();
                            while st.gen.load(Ordering::Acquire) == seen_gen
                                && !st.active_step.load(Ordering::Acquire)
                                && !st.shutdown.load(Ordering::Acquire)
                            {
                                guard = st.cv.wait(guard).unwrap();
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

    /// Wakes all worker threads into zero-lock spin mode for an active 40-layer forward pass.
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
        let mut stack_off = [0usize; 64];
        let mut heap_off: Vec<usize> = Vec::new();
        let job_mid_row_off: &[usize] = if jobs.len() <= 64 {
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
        if self.mid_q8_buf.len() < need_q8 {
            self.mid_q8_buf.resize(need_q8, 0);
        }
        if self.mid_sc_buf.len() < need_sc {
            self.mid_sc_buf.resize(need_sc, 0.0);
        }
        let simd = self.simd;
        let n_blk_h = hidden / 16;

        // Phase 1: W13 + SwiGLU + inline Q8Row16 quantization (64-row = 4-block tiles, 4 output rows fused!)
        // Zero `mid_buf` F32 round-trip and ZERO serial quantization barrier between W13 and W2!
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
                let mut xq_ptrs = [std::ptr::null::<i8>(); 16];
                let mut xs_ptrs = [std::ptr::null::<f32>(); 16];
                let mut mq_ptrs = [std::ptr::null_mut::<i8>(); 16];
                let mut ms_ptrs = [std::ptr::null_mut::<f32>(); 16];
                for t in 0..m {
                    let r = job.row_indices[t] as usize;
                    xq_ptrs[t] = c.x_q8_ptr.add(r * c.hidden);
                    xs_ptrs[t] = c.x_scales_ptr.add(r * c.n_blk_h);
                    mq_ptrs[t] = c.mid_q8_ptr.add((mid_row0 + t) * c.inter);
                    ms_ptrs[t] = c.mid_sc_ptr.add((mid_row0 + t) * c.n_blk_i);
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
                    c.simd,
                );
            }
        }
        self.run_parallel(w13_total_tasks, &w13_ctx as *const W13RawCtx as usize, run_w13_raw);

        // Phase 2: W2 (128-row tiles, 4 output rows fused!) straight into mapped `out_ptr`!
        const W2_TILE: usize = 128;
        let w2_tiles_per_job = hidden.div_ceil(W2_TILE);
        let w2_total_tasks = jobs.len() * w2_tiles_per_job;

        struct W2RawCtx {
            jobs_ptr: *const CpuExpertJob,
            mid_off_ptr: *const usize,
            mid_q8_ptr: *const i8,
            mid_sc_ptr: *const f32,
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
                let mut xq_ptrs = [std::ptr::null::<i8>(); 16];
                let mut xs_ptrs = [std::ptr::null::<f32>(); 16];
                let mut out_ptrs = [std::ptr::null_mut::<f32>(); 16];
                for t in 0..m {
                    xq_ptrs[t] = c.mid_q8_ptr.add((mid_row0 + t) * c.inter);
                    xs_ptrs[t] = c.mid_sc_ptr.add((mid_row0 + t) * c.n_blk_i);
                    out_ptrs[t] = c.out_buf_ptr.add((job.out_indices[t] as usize) * c.hidden);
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
        self.run_parallel(w2_total_tasks, &w2_ctx as *const W2RawCtx as usize, run_w2_raw);
    }

    /// Quantizes ONLY active rows referenced by `jobs` (in parallel across the AVX pool!),
    /// executes all `jobs`, and multiplies each output row `out_buf[m * hidden ..]` by
    /// `out_weights[m]` so GPU `moe_reduce_rows` reduces GPU + CPU slots losslessly with 0 new kernels.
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
        let mut active_rows = Vec::with_capacity(batch_rows.min(jobs.len() * 8));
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
    shutdown: AtomicBool,
    sleeping: AtomicBool,
    waiter_sleeping: AtomicBool,
    mutex: Mutex<u64>,
    cv: Condvar,
    done_mutex: Mutex<u64>,
    done_cv: Condvar,
}

/// Dedicated background coordinator thread servicing GPU mapped doorbell requests across all
/// 40 layers concurrently with a single `AutoGraph` CUDA/HIP Graph replay.
pub struct DoorbellCoordinator {
    shared: Arc<CoordShared>,
    pool: Arc<Mutex<CpuMoePool>>,
    slab_ptrs: Arc<Vec<AtomicUsize>>,
    ring_host_ptr: usize,
    num_layers: usize,
    num_experts: usize,
    pub n_threads: usize,
    pub simd: CpuSimdTier,
    pub use_avx2: bool,
    handle: Option<JoinHandle<()>>,
}

impl DoorbellCoordinator {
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
                pin_thread_to_physical_core(1);
            }
            let mut seen_seq = 0u64;
            let mut jobs: Vec<CpuExpertJob> = Vec::with_capacity(64);
            let mut job_eids: Vec<usize> = Vec::with_capacity(64);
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

                let mut pool = pool_bg.lock().unwrap();
                pool.begin_active_step();
                for layer in 0..num_layers {
                    let t_w0 = if prof_on { Some(std::time::Instant::now()) } else { None };
                    let slot_base = ring_host_ptr + DOORBELL_HEADER_BYTES + layer * DOORBELL_LAYER_STRIDE;
                    let req_ptr = unsafe { &*(slot_base as *const AtomicU64) };
                    while req_ptr.load(Ordering::Acquire) < cur_seq {
                        if st.shutdown.load(Ordering::Acquire) {
                            pool.end_active_step();
                            return;
                        }
                        std::hint::spin_loop();
                    }
                    if let Some(tw) = t_w0 {
                        wait_ns += tw.elapsed().as_nanos() as u64;
                    }

                    let miss_cnt = unsafe {
                        (*((slot_base + DOORBELL_OFF_MISS_CNT) as *const AtomicU32)).load(Ordering::Acquire)
                    } as usize;
                    if miss_cnt == 0 {
                        continue;
                    }
                    let t_c0 = if prof_on { Some(std::time::Instant::now()) } else { None };

                    jobs.clear();
                    job_eids.clear();
                    let ids_ptr = (slot_base + DOORBELL_OFF_IDS) as *const u16;
                    let miss_ptr = (slot_base + DOORBELL_OFF_MISS_PAIR) as *const u16;
                    let mc = miss_cnt.min(64);
                    for m in 0..mc {
                        let pair = unsafe { std::ptr::read_volatile(miss_ptr.add(m)) } as usize;
                        let r = pair >> 3;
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

                    let x_q8_ptr = (slot_base + DOORBELL_OFF_X_Q8) as *const i8;
                    let x_sc_ptr = (slot_base + DOORBELL_OFF_X_SCALES) as *const f32;
                    let out_ptr = (slot_base + DOORBELL_OFF_OUT_F32) as *mut f32;
                    pool.execute_prequantized(x_q8_ptr, x_sc_ptr, hidden, inter, &jobs, out_ptr);

                    let done_ptr = unsafe { &*((slot_base + DOORBELL_OFF_DONE_SEQ) as *const AtomicU64) };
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
            n_threads,
            simd,
            use_avx2,
            handle: Some(handle),
        }
    }

    /// Updates a `(layer, expert)` Tier-1 RAM slab pointer lock-free (used by partitioned VRAM+RAM
    /// 16 GB DRAM setups when an adaptive rebalance swaps an expert between VRAM and RAM).
    #[inline]
    pub fn update_slab_ptr(&self, layer: usize, exp: usize, ptr: usize) {
        let idx = layer * self.num_experts + exp;
        if let Some(slot) = self.slab_ptrs.get(idx) {
            slot.store(ptr, Ordering::Release);
        }
    }

    /// Runs a lossless CPU prefill expert batch on the shared already-pinned AVX pool (while the
    /// decode coordinator is idle during prefill, overlapped concurrently with GPU prefill MoE!).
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

    /// Writes `step_seq` into the mapped ring's 64-byte global header (for zero-arg-update
    /// CUDA/HIP Graph replay!) and arms the coordinator right before queuing Layer 0.
    #[inline]
    pub fn arm_step(&self, step_seq: u64) {
        let hdr_seq = unsafe { &*(self.ring_host_ptr as *const AtomicU64) };
        hdr_seq.store(step_seq, Ordering::Release);
        self.shared.target_seq.store(step_seq, Ordering::SeqCst);
        if self.shared.sleeping.load(Ordering::SeqCst) {
            let mut g = self.shared.mutex.lock().unwrap();
            *g = step_seq;
            self.shared.cv.notify_one();
        }
    }

    /// Waits for the coordinator to finish servicing all 40 layers of `step_seq` WITHOUT burning
    /// a CPU core in a busy-spin (frees a physical core for the GPU driver & avoids OS preemption).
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
            let slot_base = self.ring_host_ptr + DOORBELL_HEADER_BYTES + l * DOORBELL_LAYER_STRIDE;
            let abort_ptr = unsafe { &*((slot_base + DOORBELL_OFF_ABORT) as *const AtomicU32) };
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

        // Quick throughput sanity check (32 unique experts across 4-row batch).
        let slabs: Vec<Vec<u8>> = (0..32).map(|_| slab.clone()).collect();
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
                    n_rows: 2,
                };
                j.row_indices[0] = 0;
                j.row_indices[1] = 1;
                j.out_indices[0] = (i * 2) as u16;
                j.out_indices[1] = (i * 2 + 1) as u16;
                j
            })
            .collect();
        let mut out_bench = vec![0.0f32; 64 * hidden];
        let q8 = vec![1i8; 4 * hidden];
        let sc = vec![0.01f32; 4 * (hidden / 16)];
        pool.begin_active_step();
        pool.execute_prequantized(q8.as_ptr(), sc.as_ptr(), hidden, inter, &jobs, out_bench.as_mut_ptr());
        let t0 = std::time::Instant::now();
        for _ in 0..10 {
            pool.execute_prequantized(q8.as_ptr(), sc.as_ptr(), hidden, inter, &jobs, out_bench.as_mut_ptr());
        }
        let us_per_exp = t0.elapsed().as_secs_f64() * 1e6 / 320.0;
        pool.end_active_step();
        eprintln!(
            "[cpu-moe-bench] simd={} threads={} m=2: {:.1} us/expert ({:.1} GB/s effective)",
            pool.simd.label(),
            pool.n_threads,
            us_per_exp,
            (layout.aligned_slab_bytes as f64 / 1e9) / (us_per_exp * 1e-6),
        );
    }
}
