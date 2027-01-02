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
    // Wave 10A: 2D L2 CTA swizzle (N-strip width 4) keeps active W strip (~3 MiB) L2-resident
    // across all M-tiles on 24 MB L2 GPUs (DGX Spark GB10) while sharing A across 4 N-tiles.
    uint32_t bx = blockIdx.x;
    uint32_t by = blockIdx.y;
    if (gridDim.x > 4u && gridDim.y > 1u) {
        constexpr uint32_t GROUP_N = 4u;
        const uint32_t lin = blockIdx.y * gridDim.x + blockIdx.x;
        const uint32_t group_tiles = GROUP_N * gridDim.y;
        const uint32_t grp = lin / group_tiles;
        const uint32_t rem = lin - grp * group_tiles;
        const uint32_t n0_grp = grp * GROUP_N;
        const uint32_t gn = min(GROUP_N, gridDim.x - n0_grp);
        by = rem / gn;
        bx = n0_grp + (rem - by * gn);
    }
    const uint32_t m0 = by * tr, n0 = bx * tn;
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
    // Wave 10A: 2D L2 CTA swizzle (N-strip width 4) keeps active W strip (~3 MiB) L2-resident
    // across all M-tiles on 24 MB L2 GPUs (DGX Spark GB10) while sharing A across 4 N-tiles.
    uint32_t bx = blockIdx.x;
    uint32_t by = blockIdx.y;
    if (gridDim.x > 4u && gridDim.y > 1u) {
        constexpr uint32_t GROUP_N = 4u;
        const uint32_t lin = blockIdx.y * gridDim.x + blockIdx.x;
        const uint32_t group_tiles = GROUP_N * gridDim.y;
        const uint32_t grp = lin / group_tiles;
        const uint32_t rem = lin - grp * group_tiles;
        const uint32_t n0_grp = grp * GROUP_N;
        const uint32_t gn = min(GROUP_N, gridDim.x - n0_grp);
        by = rem / gn;
        bx = n0_grp + (rem - by * gn);
    }
    const uint32_t m0 = by * tr, n0 = bx * tn;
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

    // Single-pass register cache for `k_cols <= 4096` (<= 4 float4/thread -> 0 second global read!).
    if (k4 <= 1024u) {
        float4 cached[4];
        float amax = 0.0f;
        #pragma unroll
        for (uint32_t step = 0u; step < 4u; ++step) {
            uint32_t i = tid + step * 256u;
            if (i < k4) {
                float4 v = __ldg(src4 + i);
                cached[step] = v;
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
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

        #pragma unroll
        for (uint32_t step = 0u; step < 4u; ++step) {
            uint32_t i = tid + step * 256u;
            if (i < k4) {
                float4 v = cached[step];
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
        return;
    }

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

__device__ __forceinline__ float gs_clamped_relu2(float v, float clamp_scale) {
    if (v <= 0.0f) return 0.0f;
    float c = clamp_scale * tanhf(v / clamp_scale);
    return c * c;
}

// Fused ClampedReLU^2 + per-row absmax -> E4M3FN (`x8 [m_rows, k_cols]`) + `x_scales [m_rows]`.
// Note: `clamped_relu2(v, s) >= 0`, so `amax` needs no `fabsf`.
// Single-pass register cache for `k_cols <= 4096` (all 28 shared_w2 layers); 2-pass for larger `k_cols`
// (still eliminates the standalone clamped_relu2 read+write pass completely!).
// Grid: (m_rows, 1, 1), Block: 256. Requires `k_cols % 4 == 0`.
extern "C" __global__ void smalltide_clamped_relu2_to_fp8_rows(
    uint8_t* __restrict__ x8,
    float* __restrict__ x_scales,
    const float* __restrict__ x,
    uint32_t m_rows,
    uint32_t k_cols,
    float clamp_scale
) {
    const uint32_t r = blockIdx.x;
    if (r >= m_rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wid = tid >> 5;
    const uint32_t k4 = k_cols >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * k_cols);
    uint32_t* dst4 = reinterpret_cast<uint32_t*>(x8 + static_cast<size_t>(r) * k_cols);

    if (k4 <= 1024u) {
        float4 cached[4];
        float amax = 0.0f;
        #pragma unroll
        for (uint32_t step = 0u; step < 4u; ++step) {
            uint32_t i = tid + step * 256u;
            if (i < k4) {
                float4 raw = __ldg(src4 + i);
                float4 v = make_float4(
                    gs_clamped_relu2(raw.x, clamp_scale),
                    gs_clamped_relu2(raw.y, clamp_scale),
                    gs_clamped_relu2(raw.z, clamp_scale),
                    gs_clamped_relu2(raw.w, clamp_scale)
                );
                cached[step] = v;
                amax = fmaxf(amax, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
            }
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

        #pragma unroll
        for (uint32_t step = 0u; step < 4u; ++step) {
            uint32_t i = tid + step * 256u;
            if (i < k4) {
                float4 v = cached[step];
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
        return;
    }

    float amax = 0.0f;
    for (uint32_t i = tid; i < k4; i += 256u) {
        float4 raw = __ldg(src4 + i);
        float v0 = gs_clamped_relu2(raw.x, clamp_scale);
        float v1 = gs_clamped_relu2(raw.y, clamp_scale);
        float v2 = gs_clamped_relu2(raw.z, clamp_scale);
        float v3 = gs_clamped_relu2(raw.w, clamp_scale);
        amax = fmaxf(amax, fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)));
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
        float4 raw = __ldg(src4 + i);
        float a0 = gs_clamped_relu2(raw.x, clamp_scale) * inv;
        float a1 = gs_clamped_relu2(raw.y, clamp_scale) * inv;
        float a2 = gs_clamped_relu2(raw.z, clamp_scale) * inv;
        float a3 = gs_clamped_relu2(raw.w, clamp_scale) * inv;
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

// Vectorized BF16 -> E4M3FN per-row quantization (`x8 [m_rows, k_cols]` + `x_scales [m_rows]`).
// Register-cached single-pass for `k_cols <= 4096` (all 28 shared_w2 layers); 2-pass for larger `k_cols`
// (e.g. `12288`, where one row is 24 KiB BF16 and fits in L1 cache). Zero `tanhf` ALU!
// Grid: (m_rows, 1, 1), Block: 256. Requires `k_cols % 4 == 0`.
extern "C" __global__ void smalltide_bf16_to_fp8_rows(
    uint8_t* __restrict__ x8,
    float* __restrict__ x_scales,
    const uint16_t* __restrict__ x_bf16,
    uint32_t m_rows,
    uint32_t k_cols
) {
    const uint32_t r = blockIdx.x;
    if (r >= m_rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wid = tid >> 5;
    const uint16_t* src_row = x_bf16 + static_cast<size_t>(r) * k_cols;
    uint8_t* dst_row = x8 + static_cast<size_t>(r) * k_cols;
    __shared__ float s_max[8];

    const bool vec8 = ((k_cols & 7u) == 0u)
        && ((reinterpret_cast<uintptr_t>(src_row) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(dst_row) & 7u) == 0u);

    auto pack8 = [&](uint4 raw, float inv) -> uint2 {
        float a0 = __uint_as_float((raw.x & 0xFFFFu) << 16) * inv;
        float a1 = __uint_as_float(raw.x & 0xFFFF0000u) * inv;
        float a2 = __uint_as_float((raw.y & 0xFFFFu) << 16) * inv;
        float a3 = __uint_as_float(raw.y & 0xFFFF0000u) * inv;
        float a4 = __uint_as_float((raw.z & 0xFFFFu) << 16) * inv;
        float a5 = __uint_as_float(raw.z & 0xFFFF0000u) * inv;
        float a6 = __uint_as_float((raw.w & 0xFFFFu) << 16) * inv;
        float a7 = __uint_as_float(raw.w & 0xFFFF0000u) * inv;
#if __CUDA_ARCH__ >= 890
        uint16_t p0, p1, p2, p3;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p0) : "f"(a0), "f"(a1));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p1) : "f"(a2), "f"(a3));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p2) : "f"(a4), "f"(a5));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p3) : "f"(a6), "f"(a7));
        return make_uint2(
            static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
            static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16)
        );
#else
        return make_uint2(
            encode_fp8_e4m3fn(a0) | (encode_fp8_e4m3fn(a1) << 8)
                | (encode_fp8_e4m3fn(a2) << 16) | (encode_fp8_e4m3fn(a3) << 24),
            encode_fp8_e4m3fn(a4) | (encode_fp8_e4m3fn(a5) << 8)
                | (encode_fp8_e4m3fn(a6) << 16) | (encode_fp8_e4m3fn(a7) << 24)
        );
#endif
    };

    auto amax8 = [&](uint4 raw) -> float {
        float m0 = fmaxf(
            fabsf(__uint_as_float((raw.x & 0xFFFFu) << 16)),
            fabsf(__uint_as_float(raw.x & 0xFFFF0000u))
        );
        float m1 = fmaxf(
            fabsf(__uint_as_float((raw.y & 0xFFFFu) << 16)),
            fabsf(__uint_as_float(raw.y & 0xFFFF0000u))
        );
        float m2 = fmaxf(
            fabsf(__uint_as_float((raw.z & 0xFFFFu) << 16)),
            fabsf(__uint_as_float(raw.z & 0xFFFF0000u))
        );
        float m3 = fmaxf(
            fabsf(__uint_as_float((raw.w & 0xFFFFu) << 16)),
            fabsf(__uint_as_float(raw.w & 0xFFFF0000u))
        );
        return fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
    };

    if (vec8) {
        const uint32_t k8 = k_cols >> 3;
        const uint4* src8 = reinterpret_cast<const uint4*>(src_row);
        uint2* dst8 = reinterpret_cast<uint2*>(dst_row);
        if (k8 <= 512u) {
            uint4 cached[2];
            float amax = 0.0f;
            #pragma unroll
            for (uint32_t step = 0u; step < 2u; ++step) {
                uint32_t i = tid + step * 256u;
                if (i < k8) {
                    uint4 raw = __ldg(src8 + i);
                    cached[step] = raw;
                    amax = fmaxf(amax, amax8(raw));
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            }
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
            #pragma unroll
            for (uint32_t step = 0u; step < 2u; ++step) {
                uint32_t i = tid + step * 256u;
                if (i < k8) dst8[i] = pack8(cached[step], inv);
            }
            return;
        }
        float amax = 0.0f;
        for (uint32_t i = tid; i < k8; i += 256u) {
            amax = fmaxf(amax, amax8(__ldg(src8 + i)));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }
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
        for (uint32_t i = tid; i < k8; i += 256u) {
            dst8[i] = pack8(__ldg(src8 + i), inv);
        }
        return;
    }

    const uint32_t k4 = k_cols >> 2;
    const uint2* src4 = reinterpret_cast<const uint2*>(src_row);
    uint32_t* dst4 = reinterpret_cast<uint32_t*>(dst_row);
    float amax = 0.0f;
    for (uint32_t i = tid; i < k4; i += 256u) {
        float4 v = decode_bf16x4(__ldg(src4 + i));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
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
        float4 v = decode_bf16x4(__ldg(src4 + i));
        float a0 = v.x * inv, a1 = v.y * inv, a2 = v.z * inv, a3 = v.w * inv;
#if __CUDA_ARCH__ >= 890
        uint16_t lo, hi;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(a0), "f"(a1));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(a2), "f"(a3));
        dst4[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
#else
        dst4[i] = encode_fp8_e4m3fn(a0) | (encode_fp8_e4m3fn(a1) << 8)
            | (encode_fp8_e4m3fn(a2) << 16) | (encode_fp8_e4m3fn(a3) << 24);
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

template <bool OUT_BF16>
__device__ __forceinline__ void gemm_fp8_store_pair(
    void* __restrict__ y_raw,
    size_t idx,
    bool two,
    bool pair_aligned,
    float v0,
    float v1
) {
    if constexpr (OUT_BF16) {
        uint16_t* d = reinterpret_cast<uint16_t*>(y_raw) + idx;
        if (two && pair_aligned) {
            uint32_t pk = pack_bf16x2_rne(v0, v1);
            asm volatile("st.global.cs.u32 [%0], %1;\n" :: "l"(d), "r"(pk) : "memory");
        } else {
            d[0] = f32_to_bf16_rne(v0);
            if (two) d[1] = f32_to_bf16_rne(v1);
        }
    } else {
        float* d = reinterpret_cast<float*>(y_raw) + idx;
        if (two && pair_aligned) {
            asm volatile("st.global.cs.v2.f32 [%0], {%1, %2};\n" :: "l"(d), "f"(v0), "f"(v1) : "memory");
        } else {
            d[0] = v0;
            if (two) d[1] = v1;
        }
    }
}

// High-throughput row-major FP8 E4M3 staged GEMM (`sm_89+`, `k_cols % 32 == 0`):
// - `GS_FP8_SPS = 4` (`128 B/row/stage` = FULL 128B cache-line `cp.async` bursts, 2x fewer stages & barriers!)
// - Zero-padding XOR swizzle `col16 ^ (row & 7u)` -> 16B aligned & 0 bank conflicts on both `cp.async` & `ldmatrix.x4`!
// - `ldmatrix.sync.aligned.m8n8.x4` loads all 4 A-regs in 1 instruction and 2 B-tiles (16 cols) in 1 instruction!
// Grid: `(ceil(n_rows / tn), ceil(m_rows / tr))`, Block: `GS_THREADS (512)`, Shared: `2 * (tr + tn) * 128` bytes.
template <bool OUT_BF16>
__device__ __forceinline__ void gemm_fp8_e4m3_staged_impl(
    void* __restrict__ y_raw,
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
    // Wave 10A: 2D L2 CTA swizzle (N-strip width 4) keeps active W strip (~3 MiB) L2-resident
    // across all M-tiles on 24 MB L2 GPUs (DGX Spark GB10) while sharing A across 4 N-tiles.
    uint32_t bx = blockIdx.x;
    uint32_t by = blockIdx.y;
    if (gridDim.x > 4u && gridDim.y > 1u) {
        constexpr uint32_t GROUP_N = 4u;
        const uint32_t lin = blockIdx.y * gridDim.x + blockIdx.x;
        const uint32_t group_tiles = GROUP_N * gridDim.y;
        const uint32_t grp = lin / group_tiles;
        const uint32_t rem = lin - grp * group_tiles;
        const uint32_t n0_grp = grp * GROUP_N;
        const uint32_t gn = min(GROUP_N, gridDim.x - n0_grp);
        by = rem / gn;
        bx = n0_grp + (rem - by * gn);
    }
    const uint32_t m0 = by * tr, n0 = bx * tn;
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
    const bool pair_aligned = ((n_rows & 1u) == 0u) && ((n0 & 1u) == 0u)
        && ((reinterpret_cast<uintptr_t>(y_raw) & (OUT_BF16 ? 3u : 7u)) == 0u);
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
                gemm_fp8_store_pair<OUT_BF16>(
                    y_raw,
                    static_cast<size_t>(m0 + row_lo) * n_rows + n0 + out,
                    two,
                    pair_aligned,
                    c[r][j][0] * (sc0 * xs_lo),
                    two ? (c[r][j][1] * (sc1 * xs_lo)) : 0.0f
                );
            }
            if (row_hi < rows_blk) {
                gemm_fp8_store_pair<OUT_BF16>(
                    y_raw,
                    static_cast<size_t>(m0 + row_hi) * n_rows + n0 + out,
                    two,
                    pair_aligned,
                    c[r][j][2] * (sc0 * xs_hi),
                    two ? (c[r][j][3] * (sc1 * xs_hi)) : 0.0f
                );
            }
        }
    }
#endif
}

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
    gemm_fp8_e4m3_staged_impl<false>(y, x8, x_scales, w, row_scales, m_rows, n_rows, k_cols, tr, tn);
}

extern "C" __global__ __launch_bounds__(GS_THREADS, 1) void smalltide_gemm_fp8_e4m3_staged_bf16(
    uint16_t* __restrict__ y,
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
    gemm_fp8_e4m3_staged_impl<true>(y, x8, x_scales, w, row_scales, m_rows, n_rows, k_cols, tr, tn);
}

// 3-Stage, 2-CTA/SM 128x128 FP8 E4M3 Tensor Core GEMM (`sm_89+`, `k_cols % 64 == 0`):
// - Tile: 128x128, K_STAGE = 64 (2 x 32-elem FP8 spans = 64 B/row/stage), 3 stages = 48 KiB SMEM/CTA
//   -> 2 CTAs/SM in 99 KiB opt-in SMEM!
// - Threads: 256 (8 warps, 2x4; each warp computes 64x32 = 4x4 m16n8k32 tiles = 64 f32 accums/thread)
//   -> `__launch_bounds__(256, 2)` guarantees 2 CTAs/SM in 64K registers!
// - Zero-bank-conflict XOR swizzle for 64 B/row (16 banks/row): `col16 ^ ((row >> 1) & 3u)` maps
//   every 8 consecutive rows in `ldmatrix.x4` and `cp.async` to all 8 distinct 4-bank groups!
// - 2D L2 CTA swizzle `GROUP_N = 8` (8 x 128 = 1024 cols, matching `4 x 256` L2 footprint).
// Grid: `(ceil(n_rows / 128), ceil(m_rows / 128))`, Block: `256`, Shared: `49152` bytes (48 KiB).
template <bool OUT_BF16, bool CLAMPED_RELU2 = false>
__device__ __forceinline__ void gemm_fp8_e4m3_3s_impl(
    void* __restrict__ y_raw,
    const uint8_t* __restrict__ x8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ w,
    const float* __restrict__ row_scales,
    uint32_t m_rows,
    uint32_t n_rows,
    uint32_t k_cols,
    float clamp_scale = 16.0f
) {
#if __CUDA_ARCH__ >= 890
    extern __shared__ __align__(16) uint8_t gsm[];
    constexpr uint32_t TILE_M = 128u;
    constexpr uint32_t TILE_N = 128u;
    constexpr uint32_t K_SPS = 2u;       // 2 x 32-elem FP8 spans per stage
    constexpr uint32_t GB = K_SPS * 32u; // 64 B/row/stage (4 x 16B)
    constexpr uint32_t STAGE = (TILE_M + TILE_N) * GB; // 16384 B/stage -> 3 stages = 49152 B (48 KiB)
    constexpr uint32_t WR = 2u;
    constexpr uint32_t WN = 4u;
    constexpr uint32_t TR = 4u; // 4 x 16 = 64 rows/warp
    constexpr uint32_t TN = 4u; // 4 x  8 = 32 cols/warp

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    const uint32_t wr = warp / WN;
    const uint32_t wn = warp % WN;

    // 2D L2 CTA swizzle (N-strip width 8 = 1024 cols).
    uint32_t bx = blockIdx.x;
    uint32_t by = blockIdx.y;
    if (gridDim.x > 8u && gridDim.y > 1u) {
        constexpr uint32_t GROUP_N = 8u;
        const uint32_t lin = blockIdx.y * gridDim.x + blockIdx.x;
        const uint32_t group_tiles = GROUP_N * gridDim.y;
        const uint32_t grp = lin / group_tiles;
        const uint32_t rem = lin - grp * group_tiles;
        const uint32_t n0_grp = grp * GROUP_N;
        const uint32_t gn = min(GROUP_N, gridDim.x - n0_grp);
        by = rem / gn;
        bx = n0_grp + (rem - by * gn);
    }

    const uint32_t m0 = by * TILE_M;
    const uint32_t n0 = bx * TILE_N;
    const uint32_t rows_blk = min(TILE_M, m_rows - m0);
    const uint32_t outs_blk = min(TILE_N, n_rows - n0);
    const uint32_t stages = k_cols >> 6; // k_cols % 64 == 0
    const uint8_t* xa = x8 + static_cast<size_t>(m0) * k_cols;
    const uint8_t* wb = w + static_cast<size_t>(n0) * k_cols;
    const size_t row_bytes = static_cast<size_t>(k_cols);

    // Precompute cp.async layout for full interior tiles (256 threads x 2 loads = 512 x 16B = 128 x 64B).
    const uint32_t cp_part = tid & 3u;
    const uint32_t cp_r0 = tid >> 2;
    const uint32_t cp_r1 = cp_r0 + 64u;
    const uint32_t cp_swz0 = (cp_part ^ ((cp_r0 >> 1) & 3u)) << 4;
    const uint32_t cp_swz1 = (cp_part ^ ((cp_r1 >> 1) & 3u)) << 4;
    const uint32_t cp_gcol = cp_part << 4;
    const bool full_tile = (rows_blk == TILE_M) && (outs_blk == TILE_N);

    // Precompute per-lane ldmatrix.x4 offsets once outside K-loop.
    const uint32_t a_lane_row = lane & 15u;
    const uint32_t a_lane_c = lane >> 4;
    const uint32_t b_lane_row = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t b_lane_c = (lane >> 3) & 1u;

    uint32_t a_safe_row[TR];
    uint32_t a_swz_mask[TR];
    bool a_row_valid[TR];
    #pragma unroll
    for (uint32_t r = 0u; r < TR; ++r) {
        uint32_t rb = wr * 64u + 16u * r;
        a_row_valid[r] = (rb < rows_blk);
        uint32_t ar = min(rb + a_lane_row, TILE_M - 1u);
        a_safe_row[r] = ar * GB;
        a_swz_mask[r] = (ar >> 1) & 3u;
    }
    uint32_t b_safe_row[TN / 2u];
    uint32_t b_swz_mask[TN / 2u];
    #pragma unroll
    for (uint32_t jp = 0u; jp < TN / 2u; ++jp) {
        uint32_t ob = wn * 32u + 16u * jp;
        uint32_t br = min(ob + b_lane_row, TILE_N - 1u);
        b_safe_row[jp] = br * GB;
        b_swz_mask[jp] = (br >> 1) & 3u;
    }

    auto stage = [&](uint32_t q, uint32_t buf) {
        uint8_t* sa = gsm + buf * STAGE;
        uint8_t* sb = sa + TILE_M * GB;
        const size_t q_off = static_cast<size_t>(q) * GB;
        if (full_tile) {
            st_cp_async16(sa + cp_r0 * GB + cp_swz0, xa + cp_r0 * row_bytes + q_off + cp_gcol);
            st_cp_async16(sa + cp_r1 * GB + cp_swz1, xa + cp_r1 * row_bytes + q_off + cp_gcol);
            st_cp_async16(sb + cp_r0 * GB + cp_swz0, wb + cp_r0 * row_bytes + q_off + cp_gcol);
            st_cp_async16(sb + cp_r1 * GB + cp_swz1, wb + cp_r1 * row_bytes + q_off + cp_gcol);
        } else {
            if (cp_r0 < rows_blk) {
                st_cp_async16(sa + cp_r0 * GB + cp_swz0, xa + cp_r0 * row_bytes + q_off + cp_gcol);
            }
            if (cp_r1 < rows_blk) {
                st_cp_async16(sa + cp_r1 * GB + cp_swz1, xa + cp_r1 * row_bytes + q_off + cp_gcol);
            }
            if (cp_r0 < outs_blk) {
                st_cp_async16(sb + cp_r0 * GB + cp_swz0, wb + cp_r0 * row_bytes + q_off + cp_gcol);
            }
            if (cp_r1 < outs_blk) {
                st_cp_async16(sb + cp_r1 * GB + cp_swz1, wb + cp_r1 * row_bytes + q_off + cp_gcol);
            }
        }
        st_cp_async_commit();
    };

    float c[TR][TN][4];
    #pragma unroll
    for (uint32_t r = 0u; r < TR; ++r) {
        #pragma unroll
        for (uint32_t j = 0u; j < TN; ++j) {
            c[r][j][0] = 0.0f; c[r][j][1] = 0.0f; c[r][j][2] = 0.0f; c[r][j][3] = 0.0f;
        }
    }

    const bool active = (wr * 64u < rows_blk) && (wn * 32u < outs_blk);

    if (stages == 0u) return;
    stage(0u, 0u);
    if (1u < stages) stage(1u, 1u);

    uint32_t buf = 0u;
    for (uint32_t q = 0u; q < stages; ++q) {
        if (q + 1u < stages) {
            st_cp_async_wait(1u);
        } else {
            st_cp_async_wait(0u);
        }
        __syncthreads();
        if (q + 2u < stages) {
            uint32_t pbuf = (buf == 0u) ? 2u : (buf - 1u);
            stage(q + 2u, pbuf);
        }
        if (active) {
            const uint8_t* sa = gsm + buf * STAGE;
            const uint8_t* sb = sa + TILE_M * GB;
            #pragma unroll
            for (uint32_t ss = 0u; ss < K_SPS; ++ss) {
                const uint32_t cb = ss * 2u;
                uint32_t b0[TN], b1[TN];
                #pragma unroll
                for (uint32_t jp = 0u; jp < TN / 2u; ++jp) {
                    uint32_t bc = (cb + b_lane_c) ^ b_swz_mask[jp];
                    gs_ldmatrix_x4(b0[jp * 2u], b1[jp * 2u], b0[jp * 2u + 1u], b1[jp * 2u + 1u],
                                   sb + b_safe_row[jp] + (bc << 4));
                }
                #pragma unroll
                for (uint32_t r = 0u; r < TR; ++r) {
                    if (a_row_valid[r]) {
                        uint32_t ac = (cb + a_lane_c) ^ a_swz_mask[r];
                        uint32_t a0, a1, a2, a3;
                        gs_ldmatrix_x4(a0, a1, a2, a3, sa + a_safe_row[r] + (ac << 4));
                        #pragma unroll
                        for (uint32_t j = 0u; j < TN; ++j) {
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
        buf = (buf == 2u) ? 0u : (buf + 1u);
    }

    if (!active) return;
    const bool pair_aligned = ((n_rows & 1u) == 0u) && ((n0 & 1u) == 0u)
        && ((reinterpret_cast<uintptr_t>(y_raw) & (OUT_BF16 ? 3u : 7u)) == 0u);
    #pragma unroll
    for (uint32_t r = 0u; r < TR; ++r) {
        const uint32_t row_lo = wr * 64u + 16u * r + g, row_hi = row_lo + 8u;
        const float xs_lo = (row_lo < rows_blk) ? x_scales[m0 + row_lo] : 0.0f;
        const float xs_hi = (row_hi < rows_blk) ? x_scales[m0 + row_hi] : 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < TN; ++j) {
            const uint32_t out = wn * 32u + 8u * j + 2u * t;
            if (out >= outs_blk) continue;
            const bool two = out + 1u < outs_blk;
            const float sc0 = row_scales[n0 + out];
            const float sc1 = two ? row_scales[n0 + out + 1u] : 0.0f;
            if (row_lo < rows_blk) {
                float v0 = c[r][j][0] * (sc0 * xs_lo);
                float v1 = two ? (c[r][j][1] * (sc1 * xs_lo)) : 0.0f;
                if constexpr (CLAMPED_RELU2) {
                    v0 = gs_clamped_relu2(v0, clamp_scale);
                    if (two) v1 = gs_clamped_relu2(v1, clamp_scale);
                }
                gemm_fp8_store_pair<OUT_BF16>(
                    y_raw,
                    static_cast<size_t>(m0 + row_lo) * n_rows + n0 + out,
                    two,
                    pair_aligned,
                    v0,
                    v1
                );
            }
            if (row_hi < rows_blk) {
                float v2 = c[r][j][2] * (sc0 * xs_hi);
                float v3 = two ? (c[r][j][3] * (sc1 * xs_hi)) : 0.0f;
                if constexpr (CLAMPED_RELU2) {
                    v2 = gs_clamped_relu2(v2, clamp_scale);
                    if (two) v3 = gs_clamped_relu2(v3, clamp_scale);
                }
                gemm_fp8_store_pair<OUT_BF16>(
                    y_raw,
                    static_cast<size_t>(m0 + row_hi) * n_rows + n0 + out,
                    two,
                    pair_aligned,
                    v2,
                    v3
                );
            }
        }
    }
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_gemm_fp8_e4m3_3s(
    float* __restrict__ y,
    const uint8_t* __restrict__ x8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ w,
    const float* __restrict__ row_scales,
    uint32_t m_rows,
    uint32_t n_rows,
    uint32_t k_cols
) {
    gemm_fp8_e4m3_3s_impl<false>(y, x8, x_scales, w, row_scales, m_rows, n_rows, k_cols);
}

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_gemm_fp8_e4m3_3s_bf16(
    uint16_t* __restrict__ y,
    const uint8_t* __restrict__ x8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ w,
    const float* __restrict__ row_scales,
    uint32_t m_rows,
    uint32_t n_rows,
    uint32_t k_cols
) {
    gemm_fp8_e4m3_3s_impl<true, false>(y, x8, x_scales, w, row_scales, m_rows, n_rows, k_cols);
}

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_gemm_fp8_e4m3_3s_clamped_relu2_bf16(
    uint16_t* __restrict__ y,
    const uint8_t* __restrict__ x8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ w,
    const float* __restrict__ row_scales,
    uint32_t m_rows,
    uint32_t n_rows,
    uint32_t k_cols,
    float clamp_scale
) {
    gemm_fp8_e4m3_3s_impl<true, true>(y, x8, x_scales, w, row_scales, m_rows, n_rows, k_cols, clamp_scale);
}

// ===========================================================================
// Wave 12.3: 3-Stage, 2-CTA/SM 128x128 BF16 Tensor Core GEMM (`sm_80+`, `k_cols % 32 == 0`)
// - Direct port of `gemm_fp8_e4m3_3s_impl`:
//   - Tile: 128x128, K_STAGE = 32 BF16 (64 B/row/stage), 3 stages = 48 KiB SMEM/CTA
//     -> 2 CTAs/SM in 99 KiB opt-in SMEM!
//   - Threads: 256 (8 warps, 2x4; each warp computes 64x32 = 4x4 m16n8k16 tiles)
//   - XOR swizzle `(col16 ^ ((row >> 1) & 3u)) << 4`, 2D L2 swizzle `GROUP_N = 8`
//   - Prefill-only: do NOT add to `is_pdl_safe`.
// Grid: `(ceil(n_rows / 128), ceil(m_rows / 128))`, Block: `256`, Shared: `49152` bytes (48 KiB).
// ===========================================================================
template <bool OUT_BF16, bool CLAMPED_RELU2 = false>
__device__ __forceinline__ void gemm_bf16_3s_impl(
    void* __restrict__ y_raw,
    const uint16_t* __restrict__ xb,
    const uint16_t* __restrict__ w,
    uint32_t m_rows,
    uint32_t n_rows,
    uint32_t k_cols,
    float clamp_scale = 16.0f
) {
#if __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) uint8_t gsm[];
    constexpr uint32_t TILE_M = 128u;
    constexpr uint32_t TILE_N = 128u;
    constexpr uint32_t K_SPS = 2u;       // 2 x 16-elem BF16 spans per stage (K_STAGE = 32)
    constexpr uint32_t GB = K_SPS * 32u; // 64 B/row/stage (4 x 16B)
    constexpr uint32_t STAGE = (TILE_M + TILE_N) * GB; // 16384 B/stage -> 3 stages = 49152 B (48 KiB)
    constexpr uint32_t WR = 2u;
    constexpr uint32_t WN = 4u;
    constexpr uint32_t TR = 4u; // 4 x 16 = 64 rows/warp
    constexpr uint32_t TN = 4u; // 4 x  8 = 32 cols/warp

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    const uint32_t wr = warp / WN;
    const uint32_t wn = warp % WN;

    uint32_t bx = blockIdx.x;
    uint32_t by = blockIdx.y;
    if (gridDim.x > 8u && gridDim.y > 1u) {
        constexpr uint32_t GROUP_N = 8u;
        const uint32_t lin = blockIdx.y * gridDim.x + blockIdx.x;
        const uint32_t group_tiles = GROUP_N * gridDim.y;
        const uint32_t grp = lin / group_tiles;
        const uint32_t rem = lin - grp * group_tiles;
        const uint32_t n0_grp = grp * GROUP_N;
        const uint32_t gn = min(GROUP_N, gridDim.x - n0_grp);
        by = rem / gn;
        bx = n0_grp + (rem - by * gn);
    }

    const uint32_t m0 = by * TILE_M;
    const uint32_t n0 = bx * TILE_N;
    const uint32_t rows_blk = min(TILE_M, m_rows - m0);
    const uint32_t outs_blk = min(TILE_N, n_rows - n0);
    const uint32_t stages = k_cols >> 5; // k_cols % 32 == 0
    const size_t row_bytes = static_cast<size_t>(k_cols) * 2u;
    const uint8_t* xa = reinterpret_cast<const uint8_t*>(xb) + static_cast<size_t>(m0) * row_bytes;
    const uint8_t* wb = reinterpret_cast<const uint8_t*>(w) + static_cast<size_t>(n0) * row_bytes;

    const uint32_t cp_part = tid & 3u;
    const uint32_t cp_r0 = tid >> 2;
    const uint32_t cp_r1 = cp_r0 + 64u;
    const uint32_t cp_swz0 = (cp_part ^ ((cp_r0 >> 1) & 3u)) << 4;
    const uint32_t cp_swz1 = (cp_part ^ ((cp_r1 >> 1) & 3u)) << 4;
    const uint32_t cp_gcol = cp_part << 4;
    const bool full_tile = (rows_blk == TILE_M) && (outs_blk == TILE_N);

    const uint32_t a_lane_row = lane & 15u;
    const uint32_t a_lane_c = lane >> 4;
    const uint32_t b_lane_row = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t b_lane_c = (lane >> 3) & 1u;

    uint32_t a_safe_row[TR];
    uint32_t a_swz_mask[TR];
    bool a_row_valid[TR];
    #pragma unroll
    for (uint32_t r = 0u; r < TR; ++r) {
        uint32_t rb = wr * 64u + 16u * r;
        a_row_valid[r] = (rb < rows_blk);
        uint32_t ar = min(rb + a_lane_row, TILE_M - 1u);
        a_safe_row[r] = ar * GB;
        a_swz_mask[r] = (ar >> 1) & 3u;
    }
    uint32_t b_safe_row[TN / 2u];
    uint32_t b_swz_mask[TN / 2u];
    #pragma unroll
    for (uint32_t jp = 0u; jp < TN / 2u; ++jp) {
        uint32_t ob = wn * 32u + 16u * jp;
        uint32_t br = min(ob + b_lane_row, TILE_N - 1u);
        b_safe_row[jp] = br * GB;
        b_swz_mask[jp] = (br >> 1) & 3u;
    }

    auto stage = [&](uint32_t q, uint32_t buf) {
        uint8_t* sa = gsm + buf * STAGE;
        uint8_t* sb = sa + TILE_M * GB;
        const size_t q_off = static_cast<size_t>(q) * GB;
        if (full_tile) {
            st_cp_async16(sa + cp_r0 * GB + cp_swz0, xa + cp_r0 * row_bytes + q_off + cp_gcol);
            st_cp_async16(sa + cp_r1 * GB + cp_swz1, xa + cp_r1 * row_bytes + q_off + cp_gcol);
            st_cp_async16(sb + cp_r0 * GB + cp_swz0, wb + cp_r0 * row_bytes + q_off + cp_gcol);
            st_cp_async16(sb + cp_r1 * GB + cp_swz1, wb + cp_r1 * row_bytes + q_off + cp_gcol);
        } else {
            if (cp_r0 < rows_blk) {
                st_cp_async16(sa + cp_r0 * GB + cp_swz0, xa + cp_r0 * row_bytes + q_off + cp_gcol);
            }
            if (cp_r1 < rows_blk) {
                st_cp_async16(sa + cp_r1 * GB + cp_swz1, xa + cp_r1 * row_bytes + q_off + cp_gcol);
            }
            if (cp_r0 < outs_blk) {
                st_cp_async16(sb + cp_r0 * GB + cp_swz0, wb + cp_r0 * row_bytes + q_off + cp_gcol);
            }
            if (cp_r1 < outs_blk) {
                st_cp_async16(sb + cp_r1 * GB + cp_swz1, wb + cp_r1 * row_bytes + q_off + cp_gcol);
            }
        }
        st_cp_async_commit();
    };

    float c[TR][TN][4];
    #pragma unroll
    for (uint32_t r = 0u; r < TR; ++r) {
        #pragma unroll
        for (uint32_t j = 0u; j < TN; ++j) {
            c[r][j][0] = 0.0f; c[r][j][1] = 0.0f; c[r][j][2] = 0.0f; c[r][j][3] = 0.0f;
        }
    }

    const bool active = (wr * 64u < rows_blk) && (wn * 32u < outs_blk);

    if (stages == 0u) return;
    stage(0u, 0u);
    if (1u < stages) stage(1u, 1u);

    uint32_t buf = 0u;
    for (uint32_t q = 0u; q < stages; ++q) {
        if (q + 1u < stages) {
            st_cp_async_wait(1u);
        } else {
            st_cp_async_wait(0u);
        }
        __syncthreads();
        if (q + 2u < stages) {
            uint32_t pbuf = (buf == 0u) ? 2u : (buf - 1u);
            stage(q + 2u, pbuf);
        }
        if (active) {
            const uint8_t* sa = gsm + buf * STAGE;
            const uint8_t* sb = sa + TILE_M * GB;
            #pragma unroll
            for (uint32_t ss = 0u; ss < K_SPS; ++ss) {
                const uint32_t cb = ss * 2u;
                uint32_t b0[TN], b1[TN];
                #pragma unroll
                for (uint32_t jp = 0u; jp < TN / 2u; ++jp) {
                    uint32_t bc = (cb + b_lane_c) ^ b_swz_mask[jp];
                    gs_ldmatrix_x4(b0[jp * 2u], b1[jp * 2u], b0[jp * 2u + 1u], b1[jp * 2u + 1u],
                                   sb + b_safe_row[jp] + (bc << 4));
                }
                #pragma unroll
                for (uint32_t r = 0u; r < TR; ++r) {
                    if (a_row_valid[r]) {
                        uint32_t ac = (cb + a_lane_c) ^ a_swz_mask[r];
                        uint32_t a0, a1, a2, a3;
                        gs_ldmatrix_x4(a0, a1, a2, a3, sa + a_safe_row[r] + (ac << 4));
                        #pragma unroll
                        for (uint32_t j = 0u; j < TN; ++j) {
                            st_mma_m16n8k16_bf16(
                                c[r][j][0], c[r][j][1], c[r][j][2], c[r][j][3],
                                a0, a1, a2, a3, b0[j], b1[j],
                                c[r][j][0], c[r][j][1], c[r][j][2], c[r][j][3]
                            );
                        }
                    }
                }
            }
        }
        buf = (buf == 2u) ? 0u : (buf + 1u);
    }

    if (!active) return;
    const bool pair_aligned = ((n_rows & 1u) == 0u) && ((n0 & 1u) == 0u)
        && ((reinterpret_cast<uintptr_t>(y_raw) & (OUT_BF16 ? 3u : 7u)) == 0u);
    #pragma unroll
    for (uint32_t r = 0u; r < TR; ++r) {
        const uint32_t row_lo = wr * 64u + 16u * r + g, row_hi = row_lo + 8u;
        #pragma unroll
        for (uint32_t j = 0u; j < TN; ++j) {
            const uint32_t out = wn * 32u + 8u * j + 2u * t;
            if (out >= outs_blk) continue;
            const bool two = out + 1u < outs_blk;
            if (row_lo < rows_blk) {
                float v0 = c[r][j][0];
                float v1 = two ? c[r][j][1] : 0.0f;
                if constexpr (CLAMPED_RELU2) {
                    v0 = gs_clamped_relu2(v0, clamp_scale);
                    if (two) v1 = gs_clamped_relu2(v1, clamp_scale);
                }
                gemm_fp8_store_pair<OUT_BF16>(
                    y_raw,
                    static_cast<size_t>(m0 + row_lo) * n_rows + n0 + out,
                    two,
                    pair_aligned,
                    v0,
                    v1
                );
            }
            if (row_hi < rows_blk) {
                float v2 = c[r][j][2];
                float v3 = two ? c[r][j][3] : 0.0f;
                if constexpr (CLAMPED_RELU2) {
                    v2 = gs_clamped_relu2(v2, clamp_scale);
                    if (two) v3 = gs_clamped_relu2(v3, clamp_scale);
                }
                gemm_fp8_store_pair<OUT_BF16>(
                    y_raw,
                    static_cast<size_t>(m0 + row_hi) * n_rows + n0 + out,
                    two,
                    pair_aligned,
                    v2,
                    v3
                );
            }
        }
    }
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_gemm_bf16_3s(
    float* __restrict__ y,
    const uint16_t* __restrict__ xb,
    const uint16_t* __restrict__ w,
    uint32_t m_rows,
    uint32_t n_rows,
    uint32_t k_cols
) {
    gemm_bf16_3s_impl<false, false>(y, xb, w, m_rows, n_rows, k_cols);
}

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_gemm_bf16_3s_bf16(
    uint16_t* __restrict__ y,
    const uint16_t* __restrict__ xb,
    const uint16_t* __restrict__ w,
    uint32_t m_rows,
    uint32_t n_rows,
    uint32_t k_cols
) {
    gemm_bf16_3s_impl<true, false>(y, xb, w, m_rows, n_rows, k_cols);
}

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_gemm_bf16_3s_clamped_relu2_bf16(
    uint16_t* __restrict__ y,
    const uint16_t* __restrict__ xb,
    const uint16_t* __restrict__ w,
    uint32_t m_rows,
    uint32_t n_rows,
    uint32_t k_cols,
    float clamp_scale
) {
    gemm_bf16_3s_impl<true, true>(y, xb, w, m_rows, n_rows, k_cols, clamp_scale);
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
    // Wave 10A: 2D L2 CTA swizzle (N-strip width 4) keeps active W strip (~3 MiB) L2-resident
    // across all M-tiles on 24 MB L2 GPUs (DGX Spark GB10) while sharing A across 4 N-tiles.
    uint32_t bx = blockIdx.x;
    uint32_t by = blockIdx.y;
    if (gridDim.x > 4u && gridDim.y > 1u) {
        constexpr uint32_t GROUP_N = 4u;
        const uint32_t lin = blockIdx.y * gridDim.x + blockIdx.x;
        const uint32_t group_tiles = GROUP_N * gridDim.y;
        const uint32_t grp = lin / group_tiles;
        const uint32_t rem = lin - grp * group_tiles;
        const uint32_t n0_grp = grp * GROUP_N;
        const uint32_t gn = min(GROUP_N, gridDim.x - n0_grp);
        by = rem / gn;
        bx = n0_grp + (rem - by * gn);
    }
    const uint32_t m0 = by * tr, n0 = bx * tn;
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


// ===========================================================================
// Wave 4A.3: Virtual-concat up-to-4-segment 3-stage FP8 E4M3 GEMM (2 CTAs/SM).
// Shares x8/x_scales across up to 4 projections with per-segment OUT_BF16/F32
// and st.global.cs streaming stores.
// Grid: (total_n_tiles, ceil(m_rows / 128), 1), Block: 256, Shared: 49,152 B.
// ===========================================================================
struct GemmFp8Multi4Desc {
    uint64_t y_ptr[4];
    uint64_t w_ptr[4];
    uint64_t s_ptr[4];
    uint32_t n_rows[4];
    uint32_t tile_n_start[4];
    uint32_t out_bf16[4];
    uint32_t n_segs;
    uint32_t total_n_tiles;
};

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_gemm_fp8_e4m3_3s_multi4(
    const uint8_t* __restrict__ x8,
    const float* __restrict__ x_scales,
    uint32_t m_rows,
    uint32_t k_cols,
    GemmFp8Multi4Desc desc
) {
#if __CUDA_ARCH__ >= 890
    uint32_t gbx = blockIdx.x;
    uint32_t seg = 0u;
    if (desc.n_segs > 1u && gbx >= desc.tile_n_start[1]) seg = 1u;
    if (desc.n_segs > 2u && gbx >= desc.tile_n_start[2]) seg = 2u;
    if (desc.n_segs > 3u && gbx >= desc.tile_n_start[3]) seg = 3u;

    void* y_raw = reinterpret_cast<void*>(desc.y_ptr[seg]);
    const uint8_t* w = reinterpret_cast<const uint8_t*>(desc.w_ptr[seg]);
    const float* row_scales = reinterpret_cast<const float*>(desc.s_ptr[seg]);
    const uint32_t n_rows = desc.n_rows[seg];
    const uint32_t seg_tiles = (n_rows + 127u) >> 7;
    const bool out_bf16 = desc.out_bf16[seg] != 0u;

    uint32_t bx = gbx - desc.tile_n_start[seg];
    uint32_t by = blockIdx.y;
    if (seg_tiles > 8u && gridDim.y > 1u) {
        constexpr uint32_t GROUP_N = 8u;
        const uint32_t lin = by * seg_tiles + bx;
        const uint32_t group_tiles = GROUP_N * gridDim.y;
        const uint32_t grp = lin / group_tiles;
        const uint32_t rem = lin - grp * group_tiles;
        const uint32_t n0_grp = grp * GROUP_N;
        const uint32_t gn = min(GROUP_N, seg_tiles - n0_grp);
        by = rem / gn;
        bx = n0_grp + (rem - by * gn);
    }

    extern __shared__ __align__(16) uint8_t gsm[];
    constexpr uint32_t TILE_M = 128u;
    constexpr uint32_t TILE_N = 128u;
    constexpr uint32_t K_SPS = 2u;
    constexpr uint32_t GB = K_SPS * 32u;
    constexpr uint32_t STAGE = (TILE_M + TILE_N) * GB;
    constexpr uint32_t WN = 4u;
    constexpr uint32_t TR = 4u;
    constexpr uint32_t TN = 4u;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    const uint32_t wr = warp / WN;
    const uint32_t wn = warp % WN;

    const uint32_t m0 = by * TILE_M;
    const uint32_t n0 = bx * TILE_N;
    if (m0 >= m_rows || n0 >= n_rows) return;
    const uint32_t rows_blk = min(TILE_M, m_rows - m0);
    const uint32_t outs_blk = min(TILE_N, n_rows - n0);
    const uint32_t stages = k_cols >> 6;
    const uint8_t* xa = x8 + static_cast<size_t>(m0) * k_cols;
    const uint8_t* wb = w + static_cast<size_t>(n0) * k_cols;
    const size_t row_bytes = static_cast<size_t>(k_cols);

    const uint32_t cp_part = tid & 3u;
    const uint32_t cp_r0 = tid >> 2;
    const uint32_t cp_r1 = cp_r0 + 64u;
    const uint32_t cp_swz0 = (cp_part ^ ((cp_r0 >> 1) & 3u)) << 4;
    const uint32_t cp_swz1 = (cp_part ^ ((cp_r1 >> 1) & 3u)) << 4;
    const uint32_t cp_gcol = cp_part << 4;
    const bool full_tile = (rows_blk == TILE_M) && (outs_blk == TILE_N);

    const uint32_t a_lane_row = lane & 15u;
    const uint32_t a_lane_c = lane >> 4;
    const uint32_t b_lane_row = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t b_lane_c = (lane >> 3) & 1u;

    uint32_t a_safe_row[TR];
    uint32_t a_swz_mask[TR];
    bool a_row_valid[TR];
    #pragma unroll
    for (uint32_t r = 0u; r < TR; ++r) {
        uint32_t rb = wr * 64u + 16u * r;
        a_row_valid[r] = (rb < rows_blk);
        uint32_t ar = min(rb + a_lane_row, TILE_M - 1u);
        a_safe_row[r] = ar * GB;
        a_swz_mask[r] = (ar >> 1) & 3u;
    }
    uint32_t b_safe_row[TN / 2u];
    uint32_t b_swz_mask[TN / 2u];
    #pragma unroll
    for (uint32_t jp = 0u; jp < TN / 2u; ++jp) {
        uint32_t ob = wn * 32u + 16u * jp;
        uint32_t br = min(ob + b_lane_row, TILE_N - 1u);
        b_safe_row[jp] = br * GB;
        b_swz_mask[jp] = (br >> 1) & 3u;
    }

    auto stage = [&](uint32_t q, uint32_t buf) {
        uint8_t* sa = gsm + buf * STAGE;
        uint8_t* sb = sa + TILE_M * GB;
        const size_t q_off = static_cast<size_t>(q) * GB;
        if (full_tile) {
            st_cp_async16(sa + cp_r0 * GB + cp_swz0, xa + cp_r0 * row_bytes + q_off + cp_gcol);
            st_cp_async16(sa + cp_r1 * GB + cp_swz1, xa + cp_r1 * row_bytes + q_off + cp_gcol);
            st_cp_async16(sb + cp_r0 * GB + cp_swz0, wb + cp_r0 * row_bytes + q_off + cp_gcol);
            st_cp_async16(sb + cp_r1 * GB + cp_swz1, wb + cp_r1 * row_bytes + q_off + cp_gcol);
        } else {
            if (cp_r0 < rows_blk) st_cp_async16(sa + cp_r0 * GB + cp_swz0, xa + cp_r0 * row_bytes + q_off + cp_gcol);
            if (cp_r1 < rows_blk) st_cp_async16(sa + cp_r1 * GB + cp_swz1, xa + cp_r1 * row_bytes + q_off + cp_gcol);
            if (cp_r0 < outs_blk) st_cp_async16(sb + cp_r0 * GB + cp_swz0, wb + cp_r0 * row_bytes + q_off + cp_gcol);
            if (cp_r1 < outs_blk) st_cp_async16(sb + cp_r1 * GB + cp_swz1, wb + cp_r1 * row_bytes + q_off + cp_gcol);
        }
        st_cp_async_commit();
    };

    float c[TR][TN][4];
    #pragma unroll
    for (uint32_t r = 0u; r < TR; ++r)
        #pragma unroll
        for (uint32_t j = 0u; j < TN; ++j)
            c[r][j][0] = c[r][j][1] = c[r][j][2] = c[r][j][3] = 0.0f;

    const bool active = (wr * 64u < rows_blk) && (wn * 32u < outs_blk);
    if (stages == 0u) return;
    stage(0u, 0u);
    if (1u < stages) stage(1u, 1u);

    uint32_t buf = 0u;
    for (uint32_t q = 0u; q < stages; ++q) {
        if (q + 1u < stages) st_cp_async_wait(1u);
        else st_cp_async_wait(0u);
        __syncthreads();
        if (q + 2u < stages) {
            uint32_t pbuf = (buf == 0u) ? 2u : (buf - 1u);
            stage(q + 2u, pbuf);
        }
        if (active) {
            const uint8_t* sa = gsm + buf * STAGE;
            const uint8_t* sb = sa + TILE_M * GB;
            #pragma unroll
            for (uint32_t ss = 0u; ss < K_SPS; ++ss) {
                const uint32_t cb = ss * 2u;
                uint32_t b0[TN], b1[TN];
                #pragma unroll
                for (uint32_t jp = 0u; jp < TN / 2u; ++jp) {
                    uint32_t bc = (cb + b_lane_c) ^ b_swz_mask[jp];
                    gs_ldmatrix_x4(b0[jp * 2u], b1[jp * 2u], b0[jp * 2u + 1u], b1[jp * 2u + 1u],
                                   sb + b_safe_row[jp] + (bc << 4));
                }
                #pragma unroll
                for (uint32_t r = 0u; r < TR; ++r) {
                    if (a_row_valid[r]) {
                        uint32_t ac = (cb + a_lane_c) ^ a_swz_mask[r];
                        uint32_t a0, a1, a2, a3;
                        gs_ldmatrix_x4(a0, a1, a2, a3, sa + a_safe_row[r] + (ac << 4));
                        #pragma unroll
                        for (uint32_t j = 0u; j < TN; ++j) {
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
        buf = (buf == 2u) ? 0u : (buf + 1u);
    }
    if (!active) return;
    if (out_bf16) {
        const bool pair_aligned = ((n_rows & 1u) == 0u) && ((n0 & 1u) == 0u)
            && ((reinterpret_cast<uintptr_t>(y_raw) & 3u) == 0u);
        #pragma unroll
        for (uint32_t r = 0u; r < TR; ++r) {
            const uint32_t row_lo = wr * 64u + 16u * r + g, row_hi = row_lo + 8u;
            const float xs_lo = (row_lo < rows_blk) ? x_scales[m0 + row_lo] : 0.0f;
            const float xs_hi = (row_hi < rows_blk) ? x_scales[m0 + row_hi] : 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < TN; ++j) {
                const uint32_t out = wn * 32u + 8u * j + 2u * t;
                if (out >= outs_blk) continue;
                const bool two = out + 1u < outs_blk;
                const float sc0 = row_scales[n0 + out];
                const float sc1 = two ? row_scales[n0 + out + 1u] : 0.0f;
                if (row_lo < rows_blk) {
                    gemm_fp8_store_pair<true>(y_raw, static_cast<size_t>(m0 + row_lo) * n_rows + n0 + out, two, pair_aligned,
                                              c[r][j][0] * (sc0 * xs_lo), two ? (c[r][j][1] * (sc1 * xs_lo)) : 0.0f);
                }
                if (row_hi < rows_blk) {
                    gemm_fp8_store_pair<true>(y_raw, static_cast<size_t>(m0 + row_hi) * n_rows + n0 + out, two, pair_aligned,
                                              c[r][j][2] * (sc0 * xs_hi), two ? (c[r][j][3] * (sc1 * xs_hi)) : 0.0f);
                }
            }
        }
    } else {
        const bool pair_aligned = ((n_rows & 1u) == 0u) && ((n0 & 1u) == 0u)
            && ((reinterpret_cast<uintptr_t>(y_raw) & 7u) == 0u);
        #pragma unroll
        for (uint32_t r = 0u; r < TR; ++r) {
            const uint32_t row_lo = wr * 64u + 16u * r + g, row_hi = row_lo + 8u;
            const float xs_lo = (row_lo < rows_blk) ? x_scales[m0 + row_lo] : 0.0f;
            const float xs_hi = (row_hi < rows_blk) ? x_scales[m0 + row_hi] : 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < TN; ++j) {
                const uint32_t out = wn * 32u + 8u * j + 2u * t;
                if (out >= outs_blk) continue;
                const bool two = out + 1u < outs_blk;
                const float sc0 = row_scales[n0 + out];
                const float sc1 = two ? row_scales[n0 + out + 1u] : 0.0f;
                if (row_lo < rows_blk) {
                    gemm_fp8_store_pair<false>(y_raw, static_cast<size_t>(m0 + row_lo) * n_rows + n0 + out, two, pair_aligned,
                                               c[r][j][0] * (sc0 * xs_lo), two ? (c[r][j][1] * (sc1 * xs_lo)) : 0.0f);
                }
                if (row_hi < rows_blk) {
                    gemm_fp8_store_pair<false>(y_raw, static_cast<size_t>(m0 + row_hi) * n_rows + n0 + out, two, pair_aligned,
                                               c[r][j][2] * (sc0 * xs_hi), two ? (c[r][j][3] * (sc1 * xs_hi)) : 0.0f);
                }
            }
        }
    }
#endif
}
