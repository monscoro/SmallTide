// Chunked-prefill dense GEMM over BF16 weights with staged tiles.
//
// y[m][n] = sum_k x[m][k] w[n][k], both operands BF16 (the activations are rounded to BF16 once
// per call into `xb`), f32 accumulate. A block multiplies `tr` rows by `tn` outputs with 16 warps
// (2 x 8, each up to 80 rows x 32 outputs). The 32-input spans of both operands (64 bytes per row /
// output) are copied into shared memory two at a time, a stage ahead, with cp.async (a warp's copy
// touches rows of 64 or 128 contiguous bytes: the shape that reads at the memory limit), and each
// warp does two mma per (16 rows, 8 outputs) and span from there. `smalltide_vit_gemm_bf16` reads
// both operands from global memory inside the loop: 32 outputs' weights per 16 rows and a round
// trip per 16 inputs.
//
// The tile is the caller's choice, per call (`gemm_staged_tile` in backend.rs). An SM holds one
// block (the accumulators of 80 x 32 outputs per warp fill its register file), so the blocks run
// in waves of one per SM and a wave that is not full is time the idle SMs lose: 4096 rows x 3072
// outputs in 128 x 256 tiles is 384 blocks, two waves of 188 and a third of 8. 136 x 256 is 372
// blocks, two waves (measured 361 -> 267 us). A staged span also has a fixed cost (the copies
// and the barrier, about a third of a 128 x 256 span), so within the waves the tile is as large
// as fits.
//
// The mma slots are those of `smalltide_gemv_multi_bf16_xstream` (lane t holds inputs
// 8 t .. 8 t + 3 of the span in the first mma and 8 t + 4 .. 8 t + 7 in the second), so a row gets
// the same sums whether its chunk had 4 rows or 4096, and whatever the tile.

#pragma once

#define GS_WR 2u   // warp rows
#define GS_WN 8u   // warp columns
#define GS_TR 5u   // 16-row groups per warp
#define GS_TN 4u   // 8-output groups per warp
#define GS_SPS 2u  // spans per stage
#define GS_MAX_ROWS (GS_WR * GS_TR * 16u)
#define GS_MAX_OUTS (GS_WN * GS_TN * 8u)
#define GS_THREADS (GS_WR * GS_WN * 32u)

// f32 -> BF16 (round to nearest even), 4 values per thread.
extern "C" __global__ void smalltide_f32_to_bf16(uint16_t* __restrict__ out, const float* __restrict__ x, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i * 4u >= n) return;
    float4 v = reinterpret_cast<const float4*>(x)[i];
    reinterpret_cast<uint2*>(out)[i] = make_uint2(pack_bf16x2_rne(v.x, v.y), pack_bf16x2_rne(v.z, v.w));
}

// The same for up to 8 buffers in one launch (the distinct inputs of a few-row projection launch:
// a kernel each was 3 to 8 more launches per layer of a draft-verify step).
// Grid (sum of ceil(n / 1024)), block 256; every n a multiple of 4.
struct F2bArgs {
    const float* src[8];
    uint16_t* dst[8];
    uint32_t n[8];
    uint32_t cnt;
};
extern "C" __global__ void smalltide_f32_to_bf16_multi(F2bArgs a) {
    uint32_t si = a.cnt, blk0 = 0u;
    #pragma unroll
    for (uint32_t s = 0u; s < 8u; ++s) {
        if (s < a.cnt && si == a.cnt) {
            uint32_t nb = (a.n[s] + 1023u) >> 10;
            if (blockIdx.x < blk0 + nb) si = s; else blk0 += nb;
        }
    }
    if (si >= a.cnt) return;
    const uint32_t i = (blockIdx.x - blk0) * blockDim.x + threadIdx.x;
    if (i * 4u >= a.n[si]) return;
    float4 v = reinterpret_cast<const float4*>(a.src[si])[i];
    reinterpret_cast<uint2*>(a.dst[si])[i] = make_uint2(pack_bf16x2_rne(v.x, v.y), pack_bf16x2_rne(v.z, v.w));
}

// k_cols a multiple of 32, m_rows * k_cols a multiple of 4, 1 <= tr <= GS_MAX_ROWS,
// tn a multiple of 32 (a warp's outputs) up to GS_MAX_OUTS.
// Grid (ceil(n_rows / tn), ceil(m_rows / tr)), block GS_THREADS, shared 2 * (tr + tn) * 128 bytes.
extern "C" __global__ void smalltide_gemm_bf16_staged(
    float* __restrict__ y, const uint16_t* __restrict__ xb, const uint16_t* __restrict__ w,
    uint32_t m_rows, uint32_t n_rows, uint32_t k_cols, uint32_t tr, uint32_t tn
) {
    extern __shared__ __align__(16) uint8_t gsm[];
    const uint32_t RB = GS_SPS * 64u; // bytes per row (or output) and stage
    const uint32_t STAGE = (tr + tn) * RB;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    const uint32_t wr = warp / GS_WN, wn = warp % GS_WN;
    const uint32_t m0 = blockIdx.y * tr, n0 = blockIdx.x * tn;
    const uint32_t rows_blk = min(tr, m_rows - m0), outs_blk = min(tn, n_rows - n0);
    const bool active = wr * 16u * GS_TR < rows_blk && wn * 8u * GS_TN < outs_blk;
    const uint32_t spans = k_cols >> 5, stages = (spans + GS_SPS - 1u) / GS_SPS;
    const uint8_t* xa = reinterpret_cast<const uint8_t*>(xb) + static_cast<size_t>(m0) * k_cols * 2u;
    const uint8_t* wb = reinterpret_cast<const uint8_t*>(w) + static_cast<size_t>(n0) * k_cols * 2u;
    const size_t row_bytes = static_cast<size_t>(k_cols) * 2u;

    // Stage q: spans GS_SPS q .. of the block's rows and outputs, 16 bytes per copy.
    auto stage = [&](uint32_t q) {
        uint8_t* sa = gsm + (q & 1u) * STAGE;
        uint8_t* sb = sa + tr * RB;
        const uint32_t units = min(GS_SPS, spans - q * GS_SPS) * 4u; // 16-byte units per row in this stage
        for (uint32_t u = tid; u < 4u * GS_SPS * rows_blk; u += GS_THREADS) {
            uint32_t row = u / (4u * GS_SPS), part = u % (4u * GS_SPS);
            if (part < units) st_cp_async16(sa + row * RB + part * 16u, xa + row * row_bytes + static_cast<size_t>(q) * RB + part * 16u);
        }
        for (uint32_t u = tid; u < 4u * GS_SPS * outs_blk; u += GS_THREADS) {
            uint32_t out = u / (4u * GS_SPS), part = u % (4u * GS_SPS);
            if (part < units) st_cp_async16(sb + out * RB + part * 16u, wb + out * row_bytes + static_cast<size_t>(q) * RB + part * 16u);
        }
        st_cp_async_commit();
    };

    float c[GS_TR][GS_TN][4];
    #pragma unroll
    for (uint32_t r = 0u; r < GS_TR; ++r) {
        #pragma unroll
        for (uint32_t j = 0u; j < GS_TN; ++j) { c[r][j][0] = 0.0f; c[r][j][1] = 0.0f; c[r][j][2] = 0.0f; c[r][j][3] = 0.0f; }
    }
    stage(0u);
    for (uint32_t q = 0u; q < stages; ++q) {
        st_cp_async_wait(0u);
        __syncthreads(); // stage q is in; every warp is done with the other buffer
        if (q + 1u < stages) stage(q + 1u);
        if (!active) continue;
        const uint8_t* sa = gsm + (q & 1u) * STAGE;
        const uint8_t* sb = sa + tr * RB;
        const uint32_t nsp = min(GS_SPS, spans - q * GS_SPS);
        #pragma unroll
        for (uint32_t ss = 0u; ss < GS_SPS; ++ss) {
            if (ss < nsp) {
                // A warp's last row group may run up to 15 rows past the tile: it reads into the
                // outputs' part of the stage, and those sums are not stored. (Clamping the rows
                // costs registers the block does not have: 512 threads x 128 is the SM's file.)
                uint4 bw[GS_TN];
                #pragma unroll
                for (uint32_t j = 0u; j < GS_TN; ++j) bw[j] = reinterpret_cast<const uint4*>(sb + (wn * 8u * GS_TN + 8u * j + g) * RB + ss * 64u)[t];
                #pragma unroll
                for (uint32_t r = 0u; r < GS_TR; ++r) {
                    const uint32_t row_lo = wr * 16u * GS_TR + 16u * r + g;
                    if (row_lo - g < rows_blk) {
                        uint4 alo = reinterpret_cast<const uint4*>(sa + row_lo * RB + ss * 64u)[t];
                        uint4 ahi = reinterpret_cast<const uint4*>(sa + (row_lo + 8u) * RB + ss * 64u)[t];
                        #pragma unroll
                        for (uint32_t j = 0u; j < GS_TN; ++j) {
                            st_mma_m16n8k16_bf16(c[r][j][0], c[r][j][1], c[r][j][2], c[r][j][3], alo.x, ahi.x, alo.y, ahi.y, bw[j].x, bw[j].y,
                                                 c[r][j][0], c[r][j][1], c[r][j][2], c[r][j][3]);
                            st_mma_m16n8k16_bf16(c[r][j][0], c[r][j][1], c[r][j][2], c[r][j][3], alo.z, ahi.z, alo.w, ahi.w, bw[j].z, bw[j].w,
                                                 c[r][j][0], c[r][j][1], c[r][j][2], c[r][j][3]);
                        }
                    }
                }
            }
        }
    }
    if (!active) return;
    // c[r][j]: (row g, outputs 2t, 2t + 1) and (row g + 8, same outputs) of group r, tile j.
    #pragma unroll
    for (uint32_t r = 0u; r < GS_TR; ++r) {
        const uint32_t row_lo = wr * 16u * GS_TR + 16u * r + g, row_hi = row_lo + 8u;
        #pragma unroll
        for (uint32_t j = 0u; j < GS_TN; ++j) {
            const uint32_t out = wn * 8u * GS_TN + 8u * j + 2u * t;
            if (out >= outs_blk) continue;
            const bool two = out + 1u < outs_blk;
            if (row_lo < rows_blk) {
                float* d = y + static_cast<size_t>(m0 + row_lo) * n_rows + n0 + out;
                d[0] = c[r][j][0];
                if (two) d[1] = c[r][j][1];
            }
            if (row_hi < rows_blk) {
                float* d = y + static_cast<size_t>(m0 + row_hi) * n_rows + n0 + out;
                d[0] = c[r][j][2];
                if (two) d[1] = c[r][j][3];
            }
        }
    }
}

// Chunked-prefill dense GEMM over FP8 E4M3FN row-scaled weights with cp.async double-buffered tiles.
// Identical 16-warp tile architecture to `smalltide_gemm_bf16_staged`, using FP16 `x16` (64 B/span)
// and FP8 `w` (32 B/span -> HALF the weight SMEM!), decoded in registers via `decode_fp8x2_half2_bits`
// and accumulated via `st_mma_m16n8k16_f16` (f32 accum) with `row_scales` applied in the epilogue.
// k_cols a multiple of 32, 1 <= tr <= GS_MAX_ROWS, tn a multiple of 32 up to GS_MAX_OUTS.
// Grid (ceil(n_rows / tn), ceil(m_rows / tr)), block GS_THREADS, shared 2 * (tr * 128 + tn * 64) bytes.
extern "C" __global__ void smalltide_gemm_fp8_staged(
    float* __restrict__ y,
    const uint16_t* __restrict__ x16,
    const uint8_t* __restrict__ w,
    const float* __restrict__ row_scales,
    uint32_t m_rows,
    uint32_t n_rows,
    uint32_t k_cols,
    uint32_t tr,
    uint32_t tn
) {
    extern __shared__ __align__(16) uint8_t gsm[];
    const uint32_t RB_A = GS_SPS * 64u; // 128 B/row/stage (64 FP16)
    const uint32_t RB_B = GS_SPS * 32u; //  64 B/out/stage (64 FP8)
    const uint32_t STAGE = tr * RB_A + tn * RB_B;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    const uint32_t wr = warp / GS_WN, wn = warp % GS_WN;
    const uint32_t m0 = blockIdx.y * tr, n0 = blockIdx.x * tn;
    const uint32_t rows_blk = min(tr, m_rows - m0), outs_blk = min(tn, n_rows - n0);
    const bool active = wr * 16u * GS_TR < rows_blk && wn * 8u * GS_TN < outs_blk;
    const uint32_t spans = k_cols >> 5, stages = (spans + GS_SPS - 1u) / GS_SPS;
    const uint8_t* xa = reinterpret_cast<const uint8_t*>(x16) + static_cast<size_t>(m0) * k_cols * 2u;
    const uint8_t* wb = w + static_cast<size_t>(n0) * k_cols;
    const size_t a_row_bytes = static_cast<size_t>(k_cols) * 2u;
    const size_t b_row_bytes = static_cast<size_t>(k_cols);

    auto stage = [&](uint32_t q) {
        uint8_t* sa = gsm + (q & 1u) * STAGE;
        uint8_t* sb = sa + tr * RB_A;
        const uint32_t nsp_q = min(GS_SPS, spans - q * GS_SPS);
        const uint32_t units_a = nsp_q * 4u; // 4 x 16B per 32-elem FP16 span
        const uint32_t units_b = nsp_q * 2u; // 2 x 16B per 32-elem FP8 span
        for (uint32_t u = tid; u < 4u * GS_SPS * rows_blk; u += GS_THREADS) {
            uint32_t row = u / (4u * GS_SPS), part = u % (4u * GS_SPS);
            if (part < units_a) {
                st_cp_async16(
                    sa + row * RB_A + part * 16u,
                    xa + row * a_row_bytes + static_cast<size_t>(q) * RB_A + part * 16u
                );
            }
        }
        for (uint32_t u = tid; u < 2u * GS_SPS * outs_blk; u += GS_THREADS) {
            uint32_t out = u / (2u * GS_SPS), part = u % (2u * GS_SPS);
            if (part < units_b) {
                st_cp_async16(
                    sb + out * RB_B + part * 16u,
                    wb + out * b_row_bytes + static_cast<size_t>(q) * RB_B + part * 16u
                );
            }
        }
        st_cp_async_commit();
    };

    float c[GS_TR][GS_TN][4];
    #pragma unroll
    for (uint32_t r = 0u; r < GS_TR; ++r) {
        #pragma unroll
        for (uint32_t j = 0u; j < GS_TN; ++j) {
            c[r][j][0] = 0.0f; c[r][j][1] = 0.0f; c[r][j][2] = 0.0f; c[r][j][3] = 0.0f;
        }
    }
    stage(0u);
    for (uint32_t q = 0u; q < stages; ++q) {
        st_cp_async_wait(0u);
        __syncthreads();
        if (q + 1u < stages) stage(q + 1u);
        if (!active) continue;
        const uint8_t* sa = gsm + (q & 1u) * STAGE;
        const uint8_t* sb = sa + tr * RB_A;
        const uint32_t nsp = min(GS_SPS, spans - q * GS_SPS);
        #pragma unroll
        for (uint32_t ss = 0u; ss < GS_SPS; ++ss) {
            if (ss < nsp) {
                uint4 bw[GS_TN];
                #pragma unroll
                for (uint32_t j = 0u; j < GS_TN; ++j) {
                    uint2 raw = reinterpret_cast<const uint2*>(sb + (wn * 8u * GS_TN + 8u * j + g) * RB_B + ss * 32u)[t];
                    bw[j].x = decode_fp8x2_half2_bits(static_cast<uint16_t>(raw.x & 0xFFFFu));
                    bw[j].y = decode_fp8x2_half2_bits(static_cast<uint16_t>(raw.x >> 16));
                    bw[j].z = decode_fp8x2_half2_bits(static_cast<uint16_t>(raw.y & 0xFFFFu));
                    bw[j].w = decode_fp8x2_half2_bits(static_cast<uint16_t>(raw.y >> 16));
                }
                #pragma unroll
                for (uint32_t r = 0u; r < GS_TR; ++r) {
                    const uint32_t row_lo = wr * 16u * GS_TR + 16u * r + g;
                    if (row_lo - g < rows_blk) {
                        uint4 alo = reinterpret_cast<const uint4*>(sa + row_lo * RB_A + ss * 64u)[t];
                        uint4 ahi = reinterpret_cast<const uint4*>(sa + (row_lo + 8u) * RB_A + ss * 64u)[t];
                        #pragma unroll
                        for (uint32_t j = 0u; j < GS_TN; ++j) {
                            st_mma_m16n8k16_f16(
                                c[r][j][0], c[r][j][1], c[r][j][2], c[r][j][3],
                                alo.x, ahi.x, alo.y, ahi.y, bw[j].x, bw[j].y,
                                c[r][j][0], c[r][j][1], c[r][j][2], c[r][j][3]
                            );
                            st_mma_m16n8k16_f16(
                                c[r][j][0], c[r][j][1], c[r][j][2], c[r][j][3],
                                alo.z, ahi.z, alo.w, ahi.w, bw[j].z, bw[j].w,
                                c[r][j][0], c[r][j][1], c[r][j][2], c[r][j][3]
                            );
                        }
                    }
                }
            }
        }
    }
    if (!active) return;
    #pragma unroll
    for (uint32_t r = 0u; r < GS_TR; ++r) {
        const uint32_t row_lo = wr * 16u * GS_TR + 16u * r + g, row_hi = row_lo + 8u;
        #pragma unroll
        for (uint32_t j = 0u; j < GS_TN; ++j) {
            const uint32_t out = wn * 8u * GS_TN + 8u * j + 2u * t;
            if (out >= outs_blk) continue;
            const bool two = out + 1u < outs_blk;
            const float sc0 = row_scales[n0 + out];
            const float sc1 = two ? row_scales[n0 + out + 1u] : 0.0f;
            if (row_lo < rows_blk) {
                float* d = y + static_cast<size_t>(m0 + row_lo) * n_rows + n0 + out;
                d[0] = c[r][j][0] * sc0;
                if (two) d[1] = c[r][j][1] * sc1;
            }
            if (row_hi < rows_blk) {
                float* d = y + static_cast<size_t>(m0 + row_hi) * n_rows + n0 + out;
                d[0] = c[r][j][2] * sc0;
                if (two) d[1] = c[r][j][3] * sc1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Native FP8 E4M3 Tensor Core Prefill GEMM (`sm_89+` / Blackwell `sm_120`):
//   1. `smalltide_f32_to_fp8_rows`: per-row absmax -> E4M3FN (`x8 [m_rows, k_cols]`) + `x_scales [m_rows]`.
//   2. `smalltide_gemm_fp8_e4m3_staged`: `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`
//      with HALF the activation SMEM (64 B/row/stage vs 128 B/row/stage) and ZERO FP8->FP16 decode!
// ---------------------------------------------------------------------------

// Grid: (m_rows, 1, 1), Block: 256. Requires `k_cols % 4 == 0`.
extern "C" __global__ void smalltide_f32_to_fp8_rows(
    uint8_t* __restrict__ x8,
    float* __restrict__ x_scales,
    const float* __restrict__ x,
    uint32_t m_rows,
    uint32_t k_cols
) {
    const uint32_t r = blockIdx.x;
    if (r >= m_rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wid = tid >> 5;
    const uint32_t k4 = k_cols >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * k_cols);
    uint32_t* dst4 = reinterpret_cast<uint32_t*>(x8 + static_cast<size_t>(r) * k_cols);

    float amax = 0.0f;
    for (uint32_t i = tid; i < k4; i += 256u) {
        float4 v = __ldg(src4 + i);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    __shared__ float s_max[8];
    if (lane == 0u) s_max[wid] = amax;
    __syncthreads();
    if (wid == 0u) {
        float v = (lane < 8u) ? s_max[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
        }
        if (lane == 0u) s_max[0] = v;
    }
    __syncthreads();

    float row_max = s_max[0];
    float scale = (row_max > 1e-12f) ? (row_max / 448.0f) : 1.0f;
    float inv = (row_max > 1e-12f) ? (448.0f / row_max) : 0.0f;
    if (tid == 0u) x_scales[r] = scale;

    for (uint32_t i = tid; i < k4; i += 256u) {
        float4 v = __ldg(src4 + i);
        float a0 = v.x * inv, a1 = v.y * inv, a2 = v.z * inv, a3 = v.w * inv;
#if __CUDA_ARCH__ >= 890
        uint16_t lo, hi;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(a0), "f"(a1));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(a2), "f"(a3));
        dst4[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
#else
        uint32_t b0 = encode_fp8_e4m3fn(a0);
        uint32_t b1 = encode_fp8_e4m3fn(a1);
        uint32_t b2 = encode_fp8_e4m3fn(a2);
        uint32_t b3 = encode_fp8_e4m3fn(a3);
        dst4[i] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
#endif
    }
}

__device__ __forceinline__ void gs_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
#if __CUDA_ARCH__ >= 750
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
#else
    r0 = r1 = r2 = r3 = 0u;
#endif
}

// High-throughput row-major FP8 E4M3 staged GEMM (`sm_89+`, `k_cols % 32 == 0`):
// - `GS_FP8_SPS = 4` (`128 B/row/stage` = FULL 128B cache-line `cp.async` bursts, 2x fewer stages & barriers!)
// - Zero-padding XOR swizzle `col16 ^ (row & 7u)` -> 16B aligned & 0 bank conflicts on both `cp.async` & `ldmatrix.x4`!
// - `ldmatrix.sync.aligned.m8n8.x4` loads all 4 A-regs in 1 instruction and 2 B-tiles (16 cols) in 1 instruction!
// Grid: `(ceil(n_rows / tn), ceil(m_rows / tr))`, Block: `GS_THREADS (512)`, Shared: `2 * (tr + tn) * 128` bytes.
extern "C" __global__ __launch_bounds__(GS_THREADS, 1) void smalltide_gemm_fp8_e4m3_staged(
    float* __restrict__ y,
    const uint8_t* __restrict__ x8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ w,
    const float* __restrict__ row_scales,
    uint32_t m_rows,
    uint32_t n_rows,
    uint32_t k_cols,
    uint32_t tr,
    uint32_t tn
) {
#if __CUDA_ARCH__ >= 890
    extern __shared__ __align__(16) uint8_t gsm[];
    constexpr uint32_t FP8_SPS = 4u;
    constexpr uint32_t GB = FP8_SPS * 32u; // 128 B/row/stage (8 x 16B = 1 full cache line, 0 padding!)
    const uint32_t STAGE = (tr + tn) * GB;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    const uint32_t wr = warp / GS_WN, wn = warp % GS_WN;
    const uint32_t m0 = blockIdx.y * tr, n0 = blockIdx.x * tn;
    const uint32_t rows_blk = min(tr, m_rows - m0), outs_blk = min(tn, n_rows - n0);
    const bool active = wr * 16u * GS_TR < rows_blk && wn * 8u * GS_TN < outs_blk;
    const uint32_t spans = k_cols >> 5, stages = (spans + FP8_SPS - 1u) / FP8_SPS;
    const uint8_t* xa = x8 + static_cast<size_t>(m0) * k_cols;
    const uint8_t* wb = w + static_cast<size_t>(n0) * k_cols;
    const size_t row_bytes = static_cast<size_t>(k_cols);

    // Precompute per-lane `ldmatrix.x4` offsets once outside K-loop!
    const uint32_t a_lane_row = lane & 15u;
    const uint32_t a_lane_c = lane >> 4; // 0 for lanes 0..15, 1 for lanes 16..31
    const uint32_t b_lane_row = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t b_lane_c = (lane >> 3) & 1u;
    uint32_t a_safe_row[GS_TR];
    bool a_row_valid[GS_TR];
    #pragma unroll
    for (uint32_t r = 0u; r < GS_TR; ++r) {
        uint32_t rb = wr * 16u * GS_TR + 16u * r;
        a_row_valid[r] = (rb < rows_blk);
        a_safe_row[r] = min(rb + a_lane_row, tr - 1u);
    }
    uint32_t b_safe_row[GS_TN / 2u];
    #pragma unroll
    for (uint32_t jp = 0u; jp < GS_TN / 2u; ++jp) {
        uint32_t ob = wn * 8u * GS_TN + 16u * jp;
        b_safe_row[jp] = min(ob + b_lane_row, tn - 1u);
    }

    auto stage = [&](uint32_t q) {
        uint8_t* sa = gsm + (q & 1u) * STAGE;
        uint8_t* sb = sa + tr * GB;
        const uint32_t nsp_q = min(FP8_SPS, spans - q * FP8_SPS);
        const uint32_t units = nsp_q * 2u; // 2..8 x 16B per row
        const size_t q_off = static_cast<size_t>(q) * GB;
        if (units == 8u) {
            for (uint32_t u = tid; u < 8u * rows_blk; u += GS_THREADS) {
                uint32_t row = u >> 3, part = u & 7u;
                st_cp_async16(
                    sa + row * GB + ((part ^ (row & 7u)) << 4),
                    xa + row * row_bytes + q_off + (part << 4)
                );
            }
            for (uint32_t u = tid; u < 8u * outs_blk; u += GS_THREADS) {
                uint32_t out = u >> 3, part = u & 7u;
                st_cp_async16(
                    sb + out * GB + ((part ^ (out & 7u)) << 4),
                    wb + out * row_bytes + q_off + (part << 4)
                );
            }
        } else {
            for (uint32_t u = tid; u < 8u * rows_blk; u += GS_THREADS) {
                uint32_t row = u >> 3, part = u & 7u;
                if (part < units) {
                    st_cp_async16(
                        sa + row * GB + ((part ^ (row & 7u)) << 4),
                        xa + row * row_bytes + q_off + (part << 4)
                    );
                }
            }
            for (uint32_t u = tid; u < 8u * outs_blk; u += GS_THREADS) {
                uint32_t out = u >> 3, part = u & 7u;
                if (part < units) {
                    st_cp_async16(
                        sb + out * GB + ((part ^ (out & 7u)) << 4),
                        wb + out * row_bytes + q_off + (part << 4)
                    );
                }
            }
        }
        st_cp_async_commit();
    };

    float c[GS_TR][GS_TN][4];
    #pragma unroll
    for (uint32_t r = 0u; r < GS_TR; ++r) {
        #pragma unroll
        for (uint32_t j = 0u; j < GS_TN; ++j) {
            c[r][j][0] = 0.0f; c[r][j][1] = 0.0f; c[r][j][2] = 0.0f; c[r][j][3] = 0.0f;
        }
    }
    stage(0u);
    for (uint32_t q = 0u; q < stages; ++q) {
        st_cp_async_wait(0u);
        __syncthreads();
        if (q + 1u < stages) stage(q + 1u);
        if (!active) continue;
        const uint8_t* sa = gsm + (q & 1u) * STAGE;
        const uint8_t* sb = sa + tr * GB;
        const uint32_t nsp = min(FP8_SPS, spans - q * FP8_SPS);
        #pragma unroll
        for (uint32_t ss = 0u; ss < FP8_SPS; ++ss) {
            if (ss < nsp) {
                const uint32_t cb = ss * 2u;
                uint32_t b0[GS_TN], b1[GS_TN];
                #pragma unroll
                for (uint32_t jp = 0u; jp < GS_TN / 2u; ++jp) {
                    uint32_t br = b_safe_row[jp];
                    uint32_t bc = (cb + b_lane_c) ^ (br & 7u);
                    gs_ldmatrix_x4(b0[jp * 2u], b1[jp * 2u], b0[jp * 2u + 1u], b1[jp * 2u + 1u],
                                   sb + br * GB + (bc << 4));
                }
                #pragma unroll
                for (uint32_t r = 0u; r < GS_TR; ++r) {
                    if (a_row_valid[r]) {
                        uint32_t ar = a_safe_row[r];
                        uint32_t ac = (cb + a_lane_c) ^ (ar & 7u);
                        uint32_t a0, a1, a2, a3;
                        gs_ldmatrix_x4(a0, a1, a2, a3, sa + ar * GB + (ac << 4));
                        #pragma unroll
                        for (uint32_t j = 0u; j < GS_TN; ++j) {
                            asm volatile(
                                "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                                : "=f"(c[r][j][0]), "=f"(c[r][j][1]), "=f"(c[r][j][2]), "=f"(c[r][j][3])
                                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[j]), "r"(b1[j]),
                                  "f"(c[r][j][0]), "f"(c[r][j][1]), "f"(c[r][j][2]), "f"(c[r][j][3])
                            );
                        }
                    }
                }
            }
        }
    }
    if (!active) return;
    const bool f2_aligned = ((n_rows & 1u) == 0u) && ((reinterpret_cast<uintptr_t>(y) & 7u) == 0u);
    #pragma unroll
    for (uint32_t r = 0u; r < GS_TR; ++r) {
        const uint32_t row_lo = wr * 16u * GS_TR + 16u * r + g, row_hi = row_lo + 8u;
        const float xs_lo = (row_lo < rows_blk) ? x_scales[m0 + row_lo] : 0.0f;
        const float xs_hi = (row_hi < rows_blk) ? x_scales[m0 + row_hi] : 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < GS_TN; ++j) {
            const uint32_t out = wn * 8u * GS_TN + 8u * j + 2u * t;
            if (out >= outs_blk) continue;
            const bool two = out + 1u < outs_blk;
            const float sc0 = row_scales[n0 + out];
            const float sc1 = two ? row_scales[n0 + out + 1u] : 0.0f;
            if (row_lo < rows_blk) {
                float* d = y + static_cast<size_t>(m0 + row_lo) * n_rows + n0 + out;
                if (two && f2_aligned) {
                    *reinterpret_cast<float2*>(d) = make_float2(c[r][j][0] * (sc0 * xs_lo), c[r][j][1] * (sc1 * xs_lo));
                } else {
                    d[0] = c[r][j][0] * (sc0 * xs_lo);
                    if (two) d[1] = c[r][j][1] * (sc1 * xs_lo);
                }
            }
            if (row_hi < rows_blk) {
                float* d = y + static_cast<size_t>(m0 + row_hi) * n_rows + n0 + out;
                if (two && f2_aligned) {
                    *reinterpret_cast<float2*>(d) = make_float2(c[r][j][2] * (sc0 * xs_hi), c[r][j][3] * (sc1 * xs_hi));
                } else {
                    d[0] = c[r][j][2] * (sc0 * xs_hi);
                    if (two) d[1] = c[r][j][3] * (sc1 * xs_hi);
                }
            }
        }
    }
#endif
}

// Grid: (ceil(n_rows / tn), ceil(m_rows / tr)), Block: GS_THREADS (512), Shared: 2 * (tr * 80 + 64 * (tn + 16)) bytes.
// Neuron-major (`W_T[k_cols, n_rows]`) native FP8 E4M3 Tensor Core prefill GEMM (`sm_89+`).
template <bool W_NEURON_MAJOR>
__device__ __forceinline__ void gemm_fp8_e4m3_staged_body(
    float* __restrict__ y,
    const uint8_t* __restrict__ x8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ w,
    const float* __restrict__ row_scales,
    uint32_t m_rows,
    uint32_t n_rows,
    uint32_t k_cols,
    uint32_t tr,
    uint32_t tn
) {
#if __CUDA_ARCH__ >= 890
    extern __shared__ __align__(16) uint8_t gsm[];
    const uint32_t GB = GS_SPS * 32u; // 64 B/row/stage (64 FP8) in global memory
    const uint32_t RB = GB + 16u;     // 80 B/row/stage (20 banks) in SMEM -> 16B aligned & 0 bank conflicts!
    const uint32_t SB_STRIDE = tn + 16u; // for W_NEURON_MAJOR: [64][tn+16] (16B aligned)
    const uint32_t STAGE = W_NEURON_MAJOR ? (tr * RB + GB * SB_STRIDE) : ((tr + tn) * RB);
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    const uint32_t wr = warp / GS_WN, wn = warp % GS_WN;
    const uint32_t m0 = blockIdx.y * tr, n0 = blockIdx.x * tn;
    const uint32_t rows_blk = min(tr, m_rows - m0), outs_blk = min(tn, n_rows - n0);
    const bool active = wr * 16u * GS_TR < rows_blk && wn * 8u * GS_TN < outs_blk;
    const uint32_t spans = k_cols >> 5, stages = (spans + GS_SPS - 1u) / GS_SPS;
    const uint8_t* xa = x8 + static_cast<size_t>(m0) * k_cols;
    const uint8_t* wb = W_NEURON_MAJOR ? (w + n0) : (w + static_cast<size_t>(n0) * k_cols);
    const size_t row_bytes = static_cast<size_t>(k_cols);

    auto stage = [&](uint32_t q) {
        uint8_t* sa = gsm + (q & 1u) * STAGE;
        uint8_t* sb = sa + tr * RB;
        const uint32_t nsp_q = min(GS_SPS, spans - q * GS_SPS);
        const uint32_t units = nsp_q * 2u; // 2 x 16B per 32-elem FP8 span
        for (uint32_t u = tid; u < 2u * GS_SPS * rows_blk; u += GS_THREADS) {
            uint32_t row = u / (2u * GS_SPS), part = u % (2u * GS_SPS);
            if (part < units) {
                st_cp_async16(
                    sa + row * RB + part * 16u,
                    xa + row * row_bytes + static_cast<size_t>(q) * GB + part * 16u
                );
            }
        }
        if constexpr (W_NEURON_MAJOR) {
            const uint32_t k_cnt = nsp_q * 32u;
            const uint32_t n_u16 = outs_blk >> 4;
            const size_t k_base = static_cast<size_t>(q) * GB;
            for (uint32_t u = tid; u < k_cnt * n_u16; u += GS_THREADS) {
                uint32_t kk = u / n_u16, c16 = u % n_u16;
                st_cp_async16(
                    sb + kk * SB_STRIDE + c16 * 16u,
                    wb + (k_base + kk) * static_cast<size_t>(n_rows) + c16 * 16u
                );
            }
        } else {
            for (uint32_t u = tid; u < 2u * GS_SPS * outs_blk; u += GS_THREADS) {
                uint32_t out = u / (2u * GS_SPS), part = u % (2u * GS_SPS);
                if (part < units) {
                    st_cp_async16(
                        sb + out * RB + part * 16u,
                        wb + out * row_bytes + static_cast<size_t>(q) * GB + part * 16u
                    );
                }
            }
        }
        st_cp_async_commit();
    };

    float c[GS_TR][GS_TN][4];
    #pragma unroll
    for (uint32_t r = 0u; r < GS_TR; ++r) {
        #pragma unroll
        for (uint32_t j = 0u; j < GS_TN; ++j) {
            c[r][j][0] = 0.0f; c[r][j][1] = 0.0f; c[r][j][2] = 0.0f; c[r][j][3] = 0.0f;
        }
    }
    stage(0u);
    for (uint32_t q = 0u; q < stages; ++q) {
        st_cp_async_wait(0u);
        __syncthreads();
        if (q + 1u < stages) stage(q + 1u);
        if (!active) continue;
        const uint8_t* sa = gsm + (q & 1u) * STAGE;
        const uint8_t* sb = sa + tr * RB;
        const uint32_t nsp = min(GS_SPS, spans - q * GS_SPS);
        #pragma unroll
        for (uint32_t ss = 0u; ss < GS_SPS; ++ss) {
            if (ss < nsp) {
                uint32_t b0[GS_TN], b1[GS_TN];
                #pragma unroll
                for (uint32_t j = 0u; j < GS_TN; ++j) {
                    if constexpr (W_NEURON_MAJOR) {
                        const uint32_t out_col = wn * 8u * GS_TN + 8u * j + g;
                        const uint32_t k0 = ss * 32u + 4u * t;
                        const uint32_t k1 = k0 + 16u;
                        b0[j] = static_cast<uint32_t>(sb[(k0 + 0u) * SB_STRIDE + out_col])
                              | (static_cast<uint32_t>(sb[(k0 + 1u) * SB_STRIDE + out_col]) << 8)
                              | (static_cast<uint32_t>(sb[(k0 + 2u) * SB_STRIDE + out_col]) << 16)
                              | (static_cast<uint32_t>(sb[(k0 + 3u) * SB_STRIDE + out_col]) << 24);
                        b1[j] = static_cast<uint32_t>(sb[(k1 + 0u) * SB_STRIDE + out_col])
                              | (static_cast<uint32_t>(sb[(k1 + 1u) * SB_STRIDE + out_col]) << 8)
                              | (static_cast<uint32_t>(sb[(k1 + 2u) * SB_STRIDE + out_col]) << 16)
                              | (static_cast<uint32_t>(sb[(k1 + 3u) * SB_STRIDE + out_col]) << 24);
                    } else {
                        const uint32_t* bp = reinterpret_cast<const uint32_t*>(sb + (wn * 8u * GS_TN + 8u * j + g) * RB + ss * 32u);
                        b0[j] = bp[t];
                        b1[j] = bp[4u + t];
                    }
                }
                #pragma unroll
                for (uint32_t r = 0u; r < GS_TR; ++r) {
                    const uint32_t row_lo = wr * 16u * GS_TR + 16u * r + g;
                    if (row_lo - g < rows_blk) {
                        const uint32_t* ap_lo = reinterpret_cast<const uint32_t*>(sa + row_lo * RB + ss * 32u);
                        const uint32_t* ap_hi = reinterpret_cast<const uint32_t*>(sa + (row_lo + 8u) * RB + ss * 32u);
                        uint32_t a0 = ap_lo[t];
                        uint32_t a2 = ap_lo[4u + t];
                        uint32_t a1 = ap_hi[t];
                        uint32_t a3 = ap_hi[4u + t];
                        #pragma unroll
                        for (uint32_t j = 0u; j < GS_TN; ++j) {
                            asm volatile(
                                "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                                : "=f"(c[r][j][0]), "=f"(c[r][j][1]), "=f"(c[r][j][2]), "=f"(c[r][j][3])
                                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[j]), "r"(b1[j]),
                                  "f"(c[r][j][0]), "f"(c[r][j][1]), "f"(c[r][j][2]), "f"(c[r][j][3])
                            );
                        }
                    }
                }
            }
        }
    }
    if (!active) return;
    #pragma unroll
    for (uint32_t r = 0u; r < GS_TR; ++r) {
        const uint32_t row_lo = wr * 16u * GS_TR + 16u * r + g, row_hi = row_lo + 8u;
        const float xs_lo = (row_lo < rows_blk) ? x_scales[m0 + row_lo] : 0.0f;
        const float xs_hi = (row_hi < rows_blk) ? x_scales[m0 + row_hi] : 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < GS_TN; ++j) {
            const uint32_t out = wn * 8u * GS_TN + 8u * j + 2u * t;
            if (out >= outs_blk) continue;
            const bool two = out + 1u < outs_blk;
            const float sc0 = row_scales[n0 + out];
            const float sc1 = two ? row_scales[n0 + out + 1u] : 0.0f;
            if (row_lo < rows_blk) {
                float* d = y + static_cast<size_t>(m0 + row_lo) * n_rows + n0 + out;
                d[0] = c[r][j][0] * (sc0 * xs_lo);
                if (two) d[1] = c[r][j][1] * (sc1 * xs_lo);
            }
            if (row_hi < rows_blk) {
                float* d = y + static_cast<size_t>(m0 + row_hi) * n_rows + n0 + out;
                d[0] = c[r][j][2] * (sc0 * xs_hi);
                if (two) d[1] = c[r][j][3] * (sc1 * xs_hi);
            }
        }
    }
#endif
}

// Neuron-major (`W_T[k_cols, n_rows]`) native FP8 E4M3 Tensor Core prefill GEMM (`sm_89+`).
extern "C" __global__ void smalltide_gemm_fp8_e4m3_nt_staged(
    float* __restrict__ y,
    const uint8_t* __restrict__ x8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ w_t,
    const float* __restrict__ row_scales,
    uint32_t m_rows,
    uint32_t n_rows,
    uint32_t k_cols,
    uint32_t tr,
    uint32_t tn
) {
    gemm_fp8_e4m3_staged_body<true>(y, x8, x_scales, w_t, row_scales, m_rows, n_rows, k_cols, tr, tn);
}

// ---------------------------------------------------------------------------
// Native TF32 Tensor Core F32 Prefill GEMM (`sm_80+`):
//   Replaces scalar FP32 `gemm_f32_rows_wide` for `rows >= 64` control/router matrices (`gate`, `w_decay`, `w_beta`).
//   Tile: 64 rows x 32 outs x 16 K, 4 warps (128 threads), Static SMEM = 6.2 KB (high occupancy).
//   Grid: (ceil(n_rows / 32), ceil(m_rows / 64), 1), Block: 128. Requires `k_cols % 16 == 0`.
// ---------------------------------------------------------------------------
extern "C" __global__ void smalltide_gemm_f32_tf32_staged(
    float* __restrict__ y,
    const float* __restrict__ x,
    const float* __restrict__ w,
    uint32_t m_rows,
    uint32_t n_rows,
    uint32_t k_cols
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5; // 0..3 -> 2x2 warp grid: wr = wid>>1 (32 rows), wn = wid&1 (16 outs)
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    const uint32_t wr = wid >> 1;
    const uint32_t wn = wid & 1u;

    const uint32_t m0 = blockIdx.y * 64u;
    const uint32_t n0 = blockIdx.x * 32u;
    if (m0 >= m_rows || n0 >= n_rows) return;
    const uint32_t rows_blk = min(64u, m_rows - m0);
    const uint32_t outs_blk = min(32u, n_rows - n0);

    __shared__ uint32_t s_a[64][36];
    __shared__ uint32_t s_b[32][36];

    float c[2][2][4];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            c[r][j][0] = 0.0f; c[r][j][1] = 0.0f; c[r][j][2] = 0.0f; c[r][j][3] = 0.0f;
        }
    }

    auto to_tf32 = [&](float f) -> uint32_t {
        uint32_t out;
        asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(out) : "f"(f));
        return out;
    };

    for (uint32_t k = 0u; k < k_cols; k += 32u) {
        // 128 threads load 64x32 A (4 float4/thread) and 32x32 B (2 float4/thread), converting to TF32.
        #pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) {
            uint32_t idx = u * 128u + tid;
            uint32_t row = idx >> 3;
            uint32_t c4 = idx & 7u;
            float4 v = (row < rows_blk)
                ? __ldg(reinterpret_cast<const float4*>(x + static_cast<size_t>(m0 + row) * k_cols + k) + c4)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            s_a[row][c4 * 4u + 0u] = to_tf32(v.x);
            s_a[row][c4 * 4u + 1u] = to_tf32(v.y);
            s_a[row][c4 * 4u + 2u] = to_tf32(v.z);
            s_a[row][c4 * 4u + 3u] = to_tf32(v.w);
        }
        #pragma unroll
        for (uint32_t u = 0u; u < 2u; ++u) {
            uint32_t idx = u * 128u + tid;
            uint32_t row = idx >> 3;
            uint32_t c4 = idx & 7u;
            float4 v = (row < outs_blk)
                ? __ldg(reinterpret_cast<const float4*>(w + static_cast<size_t>(n0 + row) * k_cols + k) + c4)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            s_b[row][c4 * 4u + 0u] = to_tf32(v.x);
            s_b[row][c4 * 4u + 1u] = to_tf32(v.y);
            s_b[row][c4 * 4u + 2u] = to_tf32(v.z);
            s_b[row][c4 * 4u + 3u] = to_tf32(v.w);
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t dk = 0u; dk < 32u; dk += 8u) {
            uint32_t b0[2], b1[2];
            #pragma unroll
            for (uint32_t j = 0u; j < 2u; ++j) {
                uint32_t bn = wn * 16u + j * 8u + g;
                b0[j] = s_b[bn][dk + t];
                b1[j] = s_b[bn][dk + t + 4u];
            }
            #pragma unroll
            for (uint32_t r = 0u; r < 2u; ++r) {
                uint32_t ar = wr * 32u + r * 16u + g;
                uint32_t a0 = s_a[ar][dk + t];
                uint32_t a2 = s_a[ar][dk + t + 4u];
                uint32_t a1 = s_a[ar + 8u][dk + t];
                uint32_t a3 = s_a[ar + 8u][dk + t + 4u];
                #pragma unroll
                for (uint32_t j = 0u; j < 2u; ++j) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(c[r][j][0]), "=f"(c[r][j][1]), "=f"(c[r][j][2]), "=f"(c[r][j][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[j]), "r"(b1[j]),
                          "f"(c[r][j][0]), "f"(c[r][j][1]), "f"(c[r][j][2]), "f"(c[r][j][3])
                    );
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t r = 0u; r < 2u; ++r) {
        uint32_t r_lo = wr * 32u + r * 16u + g;
        uint32_t r_hi = r_lo + 8u;
        #pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j) {
            uint32_t col = wn * 16u + j * 8u + t * 2u;
            if (col >= outs_blk) continue;
            bool two = (col + 1u) < outs_blk;
            if (r_lo < rows_blk) {
                float* d = y + static_cast<size_t>(m0 + r_lo) * n_rows + n0 + col;
                d[0] = c[r][j][0];
                if (two) d[1] = c[r][j][1];
            }
            if (r_hi < rows_blk) {
                float* d = y + static_cast<size_t>(m0 + r_hi) * n_rows + n0 + col;
                d[0] = c[r][j][2];
                if (two) d[1] = c[r][j][3];
            }
        }
    }
}

// Small-N TF32 GEMM (`BM=16, BN=32, BK=32`, Block=128 = 4 warps x 8 N-cols) for prefill control projections
// (`w_decay N=24`, `w_beta N=72`, `idx_wk N=128`): 4x more CTAs than BM=64 so all 188 SMs stay busy!
// Grid: `(ceil(n_rows / 32), ceil(m_rows / 16), 1)`, Block: 128 (`k_cols % 32 == 0`).
extern "C" __global__ void smalltide_gemm_f32_tf32_smalln(
    float* __restrict__ y,
    const float* __restrict__ x,
    const float* __restrict__ w,
    uint32_t m_rows,
    uint32_t n_rows,
    uint32_t k_cols
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5; // 0..3 -> 1 warp per 8 N-cols
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;

    const uint32_t m0 = blockIdx.y * 16u;
    const uint32_t n0 = blockIdx.x * 32u;
    if (m0 >= m_rows || n0 >= n_rows) return;
    const uint32_t rows_blk = min(16u, m_rows - m0);
    const uint32_t outs_blk = min(32u, n_rows - n0);

    __shared__ uint32_t s_a[16][36]; // 2,304 B
    __shared__ uint32_t s_b[32][36]; // 4,608 B

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

    auto to_tf32 = [&](float f) -> uint32_t {
        uint32_t out;
        asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(out) : "f"(f));
        return out;
    };

    for (uint32_t k = 0u; k < k_cols; k += 32u) {
        // 128 threads load 16x32 A (1 float4/thread) and 32x32 B (2 float4/thread).
        {
            uint32_t row = tid >> 3;
            uint32_t c4 = tid & 7u;
            float4 v = (row < rows_blk)
                ? __ldg(reinterpret_cast<const float4*>(x + static_cast<size_t>(m0 + row) * k_cols + k) + c4)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            s_a[row][c4 * 4u + 0u] = to_tf32(v.x);
            s_a[row][c4 * 4u + 1u] = to_tf32(v.y);
            s_a[row][c4 * 4u + 2u] = to_tf32(v.z);
            s_a[row][c4 * 4u + 3u] = to_tf32(v.w);
        }
        #pragma unroll
        for (uint32_t u = 0u; u < 2u; ++u) {
            uint32_t idx = u * 128u + tid;
            uint32_t row = idx >> 3;
            uint32_t c4 = idx & 7u;
            float4 v = (row < outs_blk)
                ? __ldg(reinterpret_cast<const float4*>(w + static_cast<size_t>(n0 + row) * k_cols + k) + c4)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            s_b[row][c4 * 4u + 0u] = to_tf32(v.x);
            s_b[row][c4 * 4u + 1u] = to_tf32(v.y);
            s_b[row][c4 * 4u + 2u] = to_tf32(v.z);
            s_b[row][c4 * 4u + 3u] = to_tf32(v.w);
        }
        __syncthreads();

        uint32_t bn = wid * 8u + g;
        #pragma unroll
        for (uint32_t dk = 0u; dk < 32u; dk += 8u) {
            uint32_t a0 = s_a[g][dk + t];
            uint32_t a2 = s_a[g][dk + t + 4u];
            uint32_t a1 = s_a[g + 8u][dk + t];
            uint32_t a3 = s_a[g + 8u][dk + t + 4u];
            uint32_t b0 = s_b[bn][dk + t];
            uint32_t b1 = s_b[bn][dk + t + 4u];
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=f"(c0), "=f"(c1), "=f"(c2), "=f"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                  "f"(c0), "f"(c1), "f"(c2), "f"(c3)
            );
        }
        __syncthreads();
    }

    uint32_t col = wid * 8u + t * 2u;
    if (col < outs_blk) {
        bool two = (col + 1u) < outs_blk;
        if (g < rows_blk) {
            float* d = y + static_cast<size_t>(m0 + g) * n_rows + n0 + col;
            d[0] = c0;
            if (two) d[1] = c1;
        }
        if (g + 8u < rows_blk) {
            float* d = y + static_cast<size_t>(m0 + g + 8u) * n_rows + n0 + col;
            d[0] = c2;
            if (two) d[1] = c3;
        }
    }
}
