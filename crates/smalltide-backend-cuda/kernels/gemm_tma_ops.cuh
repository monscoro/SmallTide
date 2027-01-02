// Wave 13B: Blackwell (sm_120a / sm_121a) High-MFU Warp-Specialized TMA Prefill GEMMs.
//
// Targets (6 entry points, matching SmallTide's gemm_staged_ops.cuh tensor layout & epilogues):
//   - BF16:
//       smalltide_gemm_bf16_tma                      (FP32 output)
//       smalltide_gemm_bf16_tma_bf16                 (BF16 output)
//       smalltide_gemm_bf16_tma_clamped_relu2_bf16   (ClampedReLU^2 -> BF16 output)
//   - FP8 E4M3 (row-scaled A & B):
//       smalltide_gemm_fp8_tma                       (FP32 output)
//       smalltide_gemm_fp8_tma_bf16                  (BF16 output)
//       smalltide_gemm_fp8_tma_clamped_relu2_bf16    (ClampedReLU^2 -> BF16 output)
//
// Architecture (tuned on RTX PRO 6000 Blackwell sm_120a, also fits DGX Spark GB10 sm_121a):
//   - Tile: 128 x 128, BK_BYTES = 64 B/row/stage (K_STAGE = 32 BF16 or 64 FP8 E4M3).
//   - Pipeline: 3 stages x 16,384 B + 48 B mbarriers = 49,200 B dynamic SMEM/CTA
//     -> 2 CTAs/SM in 99 KiB (101,376 B) opt-in SMEM!
//   - Warp Specialization: 1 TMA producer warp (warp 4) + 4 MMA consumer warps (warps 0..3)
//     = 160 threads/CTA, 2 CTAs/SM = 10 warps/SM, ZERO __syncthreads() in the K-loop!
//   - Consumer warp grid: 1 x 4 (each warp computes 128 rows x 32 cols = TR=8 x TN=4 tiles):
//     maximizes B-fragment reuse (8x across M-rows), keeps B live regs small, and gives
//     contiguous 32-col warp strips in the epilogue.
//   - Hardware swizzle: CU_TENSOR_MAP_SWIZZLE_64B (`c16 ^ ((row >> 1) & 3)`), 1024B-aligned SMEM base
//     (zero static __shared__ vars, mbarriers placed after stages!).
//   - L2 locality: 2D N-strip CTA swizzle (GROUP_N = 8 BF16, GROUP_N = 4 FP8) + L2::256B TMA promotion
//     + streaming `st.global.cs.u32` BF16 stores (prevents 200 MB C writes from evicting A/B from L2).
//   - IMPORTANT ABI NOTE: `tma_a` and `tma_b` are placed FIRST in every kernel parameter list so both
//     are guaranteed 128-byte aligned in `.param` space across Windows MSVC + CUDA 13.5 and Linux NVCC.
//     (`sizeof(CUtensorMap) == 128` bytes; `cuTensorMapEncodeTiled` populates it on host.)

#pragma once

#include <stdint.h>
#include <cuda.h>
#include "cuda_compat.cuh"

#ifndef SMALLTIDE_TMA_SMEM_BYTES
#define SMALLTIDE_TMA_SMEM_BYTES 49200u // 3 * (128 + 128) * 64 + 3 * 16
#endif

// ---------------------------------------------------------------------------
// sm_120a / sm_121a PTX primitives (TMA, mbarrier, ldmatrix, mma.sync)
// ---------------------------------------------------------------------------
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

__device__ __forceinline__ uint32_t tma_smem_addr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void tma_mbar_init(uint64_t* mbar, uint32_t count) {
    uint32_t addr = tma_smem_addr(mbar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(count) : "memory");
}

__device__ __forceinline__ void tma_mbar_expect_tx(uint64_t* mbar, uint32_t bytes) {
    uint32_t addr = tma_smem_addr(mbar);
    asm volatile(
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
        :: "r"(addr), "r"(bytes) : "memory"
    );
}

__device__ __forceinline__ void tma_mbar_arrive(uint64_t* mbar) {
    uint32_t addr = tma_smem_addr(mbar);
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(addr) : "memory");
}

__device__ __forceinline__ void tma_mbar_wait(uint64_t* mbar, uint32_t parity) {
    uint32_t addr = tma_smem_addr(mbar);
    asm volatile(
        "{\n"
        ".reg .pred P1;\n"
        "LAB_TMA_WAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
        "@!P1 bra LAB_TMA_WAIT_%=;\n"
        "}\n"
        :: "r"(addr), "r"(parity) : "memory"
    );
}

__device__ __forceinline__ void tma_fence_mbar_init() {
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}

__device__ __forceinline__ void tma_load_2d(
    void* smem_dst,
    const CUtensorMap* tma_desc,
    int32_t coord_k,
    int32_t coord_m,
    uint64_t* mbar
) {
    uint32_t dst = tma_smem_addr(smem_dst);
    uint32_t mb = tma_smem_addr(mbar);
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];\n"
        :: "r"(dst), "l"(tma_desc), "r"(coord_k), "r"(coord_m), "r"(mb) : "memory"
    );
}

__device__ __forceinline__ void tma_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void tma_mma_bf16(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void tma_mma_fp8(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ float tma_clamped_relu2(float v, float clamp_scale) {
    if (v <= 0.0f) return 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(v * (1.0f / clamp_scale)));
    float c = clamp_scale * t;
#else
    float c = clamp_scale * tanhf(v / clamp_scale);
#endif
    return c * c;
}

template <bool OUT_BF16>
__device__ __forceinline__ void tma_store_pair_cs(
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

// ---------------------------------------------------------------------------
// Core 128 x 128 BK_B=64 3-stage 2-CTA/SM Warp-Specialized TMA GEMM body
//   - WM=1, WN=4 -> 4 consumer warps (each 128x32 = TR=8 x TN=4 tiles) + 1 producer warp = 160 threads
//   - Dynamic SMEM: 49,200 bytes (must start at offset 0 for SWIZZLE_64B 1024B alignment!)
//   - Grid (1D): ceil(N / 128) * ceil(M / 128), Block: 160
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint16_t tma_pack_e4m3x2(float a, float b) {
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(a), "f"(b));
    return out;
}

template <
    bool IS_FP8,
    bool OUT_BF16,
    bool CLAMPED_RELU2,
    uint32_t GROUP_N,
    bool OUT_FP8_CONST = false
>
__device__ __forceinline__ void gemm_tma_ws_128x128_impl(
    const CUtensorMap* __restrict__ tma_a,
    const CUtensorMap* __restrict__ tma_b,
    void* __restrict__ y_raw,
    const float* __restrict__ a_scales,
    const float* __restrict__ b_scales,
    uint32_t m_rows,
    uint32_t n_rows,
    uint32_t k_cols,
    float clamp_scale = 16.0f,
    float* __restrict__ y_scales = nullptr
) {
    constexpr uint32_t BM = 128u;
    constexpr uint32_t BN = 128u;
    constexpr uint32_t BK_BYTES = 64u;
    constexpr uint32_t STAGES = 3u;
    constexpr uint32_t WM = 1u;
    constexpr uint32_t WN = 4u;
    constexpr uint32_t CONS_WARPS = WM * WN; // 4
    constexpr uint32_t TR = BM / (WM * 16u); // 8
    constexpr uint32_t TN = BN / (WN * 8u);  // 4
    constexpr uint32_t ELEM_BYTES = IS_FP8 ? 1u : 2u;
    constexpr uint32_t BK_ELEM = BK_BYTES / ELEM_BYTES; // 32 BF16 or 64 FP8
    constexpr uint32_t K_SUBS = 2u; // 2 x m16n8k16 (BF16) or 2 x m16n8k32 (FP8)
    constexpr uint32_t SA_BYTES = BM * BK_BYTES;        //  8,192 B
    constexpr uint32_t SB_BYTES = BN * BK_BYTES;        //  8,192 B
    constexpr uint32_t STAGE_BYTES = SA_BYTES + SB_BYTES; // 16,384 B

    // Keep extern __shared__ unique and with NO static __shared__ vars so base is offset 0 (1024B aligned).
    extern __shared__ __align__(128) uint8_t tma_smem_buf[];
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(tma_smem_buf + STAGES * STAGE_BYTES);
    uint64_t* mbar_empty = mbar_full + STAGES;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint32_t grid_n = (n_rows + BN - 1u) / BN;
    const uint32_t grid_m = (m_rows + BM - 1u) / BM;
    const uint32_t k_tiles = (k_cols + BK_ELEM - 1u) / BK_ELEM;

    if (tid == 0u) {
        #pragma unroll
        for (uint32_t s = 0u; s < STAGES; ++s) {
            tma_mbar_init(&mbar_full[s], 1u);
            tma_mbar_init(&mbar_empty[s], CONS_WARPS);
        }
        tma_fence_mbar_init();
    }
    __syncthreads();

    // 2D L2 CTA swizzle (supports 1D grid = grid_m * grid_n OR 2D grid (grid_n, grid_m)).
    // For FP8 on 24 MiB L2 (GB10), GROUP_M keeps an 8-12 tile M-strip of A (~3-4.5 MB) 100% L2-hot
    // across all N-tiles, boosting 8K/16K GEMMs from ~145 -> 181-186 TFLOPS (+23-25%, bit-exact).
    uint32_t bx, by;
    const uint32_t lin = blockIdx.y * gridDim.x + blockIdx.x;
    if constexpr (IS_FP8) {
        const uint32_t group_m = (grid_m >= 96u) ? 12u : 8u;
        if (grid_m > group_m && grid_n > 1u) {
            const uint32_t group_tiles = group_m * grid_n;
            const uint32_t grp = lin / group_tiles;
            const uint32_t rem = lin - grp * group_tiles;
            const uint32_t m0_grp = grp * group_m;
            const uint32_t gm = min(group_m, grid_m - m0_grp);
            bx = rem / gm;
            by = m0_grp + (rem - bx * gm);
        } else {
            by = lin / grid_n;
            bx = lin - by * grid_n;
        }
    } else if (grid_n > GROUP_N && grid_m > 1u) {
        const uint32_t group_tiles = GROUP_N * grid_m;
        const uint32_t grp = lin / group_tiles;
        const uint32_t rem = lin - grp * group_tiles;
        const uint32_t n0_grp = grp * GROUP_N;
        const uint32_t gn = min(GROUP_N, grid_n - n0_grp);
        by = rem / gn;
        bx = n0_grp + (rem - by * gn);
    } else {
        by = lin / grid_n;
        bx = lin - by * grid_n;
    }
    const uint32_t m0 = by * BM;
    const uint32_t n0 = bx * BN;

    if (m0 >= m_rows || n0 >= n_rows || k_tiles == 0u) return;

    if (warp == CONS_WARPS) {
        // Producer warp: streams TMA 2D loads into 3-stage ring buffer.
        if (lane == 0u) {
            const int32_t cm = static_cast<int32_t>(m0);
            const int32_t cn = static_cast<int32_t>(n0);
            uint32_t stg = 0u;
            uint32_t phase_empty = 0u;
            for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
                if (kt >= STAGES) {
                    tma_mbar_wait(&mbar_empty[stg], phase_empty);
                    if (stg == STAGES - 1u) phase_empty ^= 1u;
                }
                uint8_t* sa = tma_smem_buf + stg * STAGE_BYTES;
                uint8_t* sb = sa + SA_BYTES;
                tma_mbar_expect_tx(&mbar_full[stg], STAGE_BYTES);
                const int32_t ck = static_cast<int32_t>(kt * BK_ELEM);
                tma_load_2d(sa, tma_a, ck, cm, &mbar_full[stg]);
                tma_load_2d(sb, tma_b, ck, cn, &mbar_full[stg]);
                if (++stg == STAGES) stg = 0u;
            }
        }
        return;
    }

    // Consumer warps (warps 0..3): pure ldmatrix.x4 + mma.sync with 2-way register double-buffering.
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    const uint32_t a_lane_row = lane & 15u;
    const uint32_t a_lane_c = lane >> 4;
    const uint32_t b_lane_row = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t b_lane_c = (lane >> 3) & 1u;

    const uint32_t a_off0 = a_lane_row * BK_BYTES;
    const uint32_t a_swz0 = (a_lane_row >> 1) & 3u;
    const uint32_t b_off0 = (warp * (TN * 8u) + b_lane_row) * BK_BYTES;
    const uint32_t b_swz0 = (b_lane_row >> 1) & 3u;

    float c[TR][TN][4];
    #pragma unroll
    for (uint32_t r = 0u; r < TR; ++r) {
        #pragma unroll
        for (uint32_t j = 0u; j < TN; ++j) {
            c[r][j][0] = 0.0f; c[r][j][1] = 0.0f; c[r][j][2] = 0.0f; c[r][j][3] = 0.0f;
        }
    }

    const uint32_t smem_base = tma_smem_addr(tma_smem_buf);
    uint32_t stg = 0u;
    uint32_t phase_full = 0u;

    for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
        tma_mbar_wait(&mbar_full[stg], phase_full);
        const uint32_t sa_base = smem_base + stg * STAGE_BYTES;
        const uint32_t sb_base = sa_base + SA_BYTES;

        constexpr uint32_t ROW16_BYTES = 16u * BK_BYTES;
        #pragma unroll
        for (uint32_t ks = 0u; ks < K_SUBS; ++ks) {
            uint32_t b0_r[TN], b1_r[TN];
            const uint32_t cb = ks * 2u;
            const uint32_t ac = (cb + a_lane_c) ^ a_swz0;
            const uint32_t bc = (cb + b_lane_c) ^ b_swz0;
            const uint32_t sa_k = sa_base + a_off0 + (ac << 4);
            const uint32_t sb_k = sb_base + b_off0 + (bc << 4);

            #pragma unroll
            for (uint32_t jp = 0u; jp < TN / 2u; ++jp) {
                tma_ldmatrix_x4(b0_r[jp * 2u], b1_r[jp * 2u],
                                b0_r[jp * 2u + 1u], b1_r[jp * 2u + 1u],
                                sb_k + jp * ROW16_BYTES);
            }

            uint32_t a_cur[4], a_nxt[4];
            tma_ldmatrix_x4(a_cur[0], a_cur[1], a_cur[2], a_cur[3], sa_k);
            #pragma unroll
            for (uint32_t r = 0u; r < TR; ++r) {
                if (r + 1u < TR) {
                    tma_ldmatrix_x4(a_nxt[0], a_nxt[1], a_nxt[2], a_nxt[3], sa_k + (r + 1u) * ROW16_BYTES);
                }
                #pragma unroll
                for (uint32_t j = 0u; j < TN; ++j) {
                    if constexpr (IS_FP8) {
                        tma_mma_fp8(c[r][j][0], c[r][j][1], c[r][j][2], c[r][j][3],
                                    a_cur[0], a_cur[1], a_cur[2], a_cur[3], b0_r[j], b1_r[j]);
                    } else {
                        tma_mma_bf16(c[r][j][0], c[r][j][1], c[r][j][2], c[r][j][3],
                                     a_cur[0], a_cur[1], a_cur[2], a_cur[3], b0_r[j], b1_r[j]);
                    }
                }
                if (r + 1u < TR) {
                    a_cur[0] = a_nxt[0]; a_cur[1] = a_nxt[1];
                    a_cur[2] = a_nxt[2]; a_cur[3] = a_nxt[3];
                }
            }
        }

        if (lane == 0u) tma_mbar_arrive(&mbar_empty[stg]);
        if (++stg == STAGES) { stg = 0u; phase_full ^= 1u; }
    }

    // Epilogue (hoist b_scales once for FP8 to eliminate TR redundant loads per column pair!)
    const uint32_t rows_blk = min(BM, m_rows - m0);
    const uint32_t outs_blk = min(BN, n_rows - n0);
    const bool pair_aligned = ((n_rows & 1u) == 0u) && ((n0 & 1u) == 0u)
        && ((reinterpret_cast<uintptr_t>(y_raw) & (OUT_BF16 ? 3u : 7u)) == 0u);

    float sc0[TN], sc1[TN];
    if constexpr (IS_FP8) {
        #pragma unroll
        for (uint32_t j = 0u; j < TN; ++j) {
            uint32_t out = warp * (TN * 8u) + j * 8u + 2u * t;
            sc0[j] = (out < outs_blk) ? b_scales[n0 + out] : 0.0f;
            sc1[j] = (out + 1u < outs_blk) ? b_scales[n0 + out + 1u] : 0.0f;
        }
    }

    if constexpr (OUT_FP8_CONST) {
        const float out_sc = (clamp_scale * clamp_scale) * (1.0f / 448.0f);
        const float inv_out_sc = 448.0f / (clamp_scale * clamp_scale);
        if (n0 == 0u && tid < rows_blk) {
            y_scales[m0 + tid] = out_sc;
        }
        if (rows_blk == BM && outs_blk == BN
            && ((n_rows & 15u) == 0u) && ((n0 & 15u) == 0u)
            && ((reinterpret_cast<uintptr_t>(y_raw) & 15u) == 0u)) {
            asm volatile("bar.sync 1, 128;" ::: "memory");
            uint8_t* s_out = tma_smem_buf;
            constexpr uint32_t S_STR = 144u; // 128B + 16B pad -> 0 bank conflicts
            #pragma unroll
            for (uint32_t r = 0u; r < TR; ++r) {
                const uint32_t row_lo = r * 16u + g;
                const uint32_t row_hi = row_lo + 8u;
                const float xs_lo = a_scales[m0 + row_lo];
                const float xs_hi = a_scales[m0 + row_hi];
                #pragma unroll
                for (uint32_t j = 0u; j < TN; ++j) {
                    const uint32_t out = warp * (TN * 8u) + j * 8u + 2u * t;
                    float v0 = tma_clamped_relu2(c[r][j][0] * (sc0[j] * xs_lo), clamp_scale) * inv_out_sc;
                    float v1 = tma_clamped_relu2(c[r][j][1] * (sc1[j] * xs_lo), clamp_scale) * inv_out_sc;
                    float v2 = tma_clamped_relu2(c[r][j][2] * (sc0[j] * xs_hi), clamp_scale) * inv_out_sc;
                    float v3 = tma_clamped_relu2(c[r][j][3] * (sc1[j] * xs_hi), clamp_scale) * inv_out_sc;
                    *reinterpret_cast<uint16_t*>(s_out + row_lo * S_STR + out) = tma_pack_e4m3x2(v0, v1);
                    *reinterpret_cast<uint16_t*>(s_out + row_hi * S_STR + out) = tma_pack_e4m3x2(v2, v3);
                }
            }
            asm volatile("bar.sync 1, 128;" ::: "memory");
            uint8_t* y8 = reinterpret_cast<uint8_t*>(y_raw) + static_cast<size_t>(m0) * n_rows + n0;
            const uint32_t col_u16 = (tid & 7u) << 4;
            const uint32_t row_b = tid >> 3;
            #pragma unroll
            for (uint32_t it = 0u; it < 8u; ++it) {
                const uint32_t rr = row_b + it * 16u;
                const uint4 v = *reinterpret_cast<const uint4*>(s_out + rr * S_STR + col_u16);
                uint4* dst = reinterpret_cast<uint4*>(y8 + static_cast<size_t>(rr) * n_rows + col_u16);
                asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
            }
            return;
        }
        uint8_t* y8 = reinterpret_cast<uint8_t*>(y_raw);
        #pragma unroll
        for (uint32_t r = 0u; r < TR; ++r) {
            const uint32_t row_lo = r * 16u + g;
            const uint32_t row_hi = row_lo + 8u;
            const float xs_lo = (row_lo < rows_blk) ? a_scales[m0 + row_lo] : 1.0f;
            const float xs_hi = (row_hi < rows_blk) ? a_scales[m0 + row_hi] : 1.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < TN; ++j) {
                const uint32_t out = warp * (TN * 8u) + j * 8u + 2u * t;
                if (out >= outs_blk) continue;
                const bool two = out + 1u < outs_blk;
                if (row_lo < rows_blk) {
                    float v0 = tma_clamped_relu2(c[r][j][0] * (sc0[j] * xs_lo), clamp_scale) * inv_out_sc;
                    float v1 = two ? (tma_clamped_relu2(c[r][j][1] * (sc1[j] * xs_lo), clamp_scale) * inv_out_sc) : 0.0f;
                    uint16_t pk = tma_pack_e4m3x2(v0, v1);
                    size_t idx = static_cast<size_t>(m0 + row_lo) * n_rows + n0 + out;
                    y8[idx] = static_cast<uint8_t>(pk & 0xFFu);
                    if (two) y8[idx + 1u] = static_cast<uint8_t>(pk >> 8);
                }
                if (row_hi < rows_blk) {
                    float v2 = tma_clamped_relu2(c[r][j][2] * (sc0[j] * xs_hi), clamp_scale) * inv_out_sc;
                    float v3 = two ? (tma_clamped_relu2(c[r][j][3] * (sc1[j] * xs_hi), clamp_scale) * inv_out_sc) : 0.0f;
                    uint16_t pk = tma_pack_e4m3x2(v2, v3);
                    size_t idx = static_cast<size_t>(m0 + row_hi) * n_rows + n0 + out;
                    y8[idx] = static_cast<uint8_t>(pk & 0xFFu);
                    if (two) y8[idx + 1u] = static_cast<uint8_t>(pk >> 8);
                }
            }
        }
        return;
    } else {
    if constexpr (OUT_BF16) {
        if (rows_blk == BM && outs_blk == BN
            && ((n_rows & 15u) == 0u) && ((n0 & 15u) == 0u)
            && ((reinterpret_cast<uintptr_t>(y_raw) & 31u) == 0u)) {
            asm volatile("bar.sync 1, 128;" ::: "memory");
            uint16_t* s_out = reinterpret_cast<uint16_t*>(tma_smem_buf);
            constexpr uint32_t S_STR = 136u;
            #pragma unroll
            for (uint32_t r = 0u; r < TR; ++r) {
                const uint32_t row_lo = r * 16u + g;
                const uint32_t row_hi = row_lo + 8u;
                const float xs_lo = IS_FP8 ? a_scales[m0 + row_lo] : 1.0f;
                const float xs_hi = IS_FP8 ? a_scales[m0 + row_hi] : 1.0f;
                #pragma unroll
                for (uint32_t j = 0u; j < TN; ++j) {
                    const uint32_t out = warp * (TN * 8u) + j * 8u + 2u * t;
                    float v0 = IS_FP8 ? c[r][j][0] * (sc0[j] * xs_lo) : c[r][j][0];
                    float v1 = IS_FP8 ? c[r][j][1] * (sc1[j] * xs_lo) : c[r][j][1];
                    float v2 = IS_FP8 ? c[r][j][2] * (sc0[j] * xs_hi) : c[r][j][2];
                    float v3 = IS_FP8 ? c[r][j][3] * (sc1[j] * xs_hi) : c[r][j][3];
                    if constexpr (CLAMPED_RELU2) {
                        v0 = tma_clamped_relu2(v0, clamp_scale);
                        v1 = tma_clamped_relu2(v1, clamp_scale);
                        v2 = tma_clamped_relu2(v2, clamp_scale);
                        v3 = tma_clamped_relu2(v3, clamp_scale);
                    }
                    *reinterpret_cast<uint32_t*>(s_out + row_lo * S_STR + out) = pack_bf16x2_rne(v0, v1);
                    *reinterpret_cast<uint32_t*>(s_out + row_hi * S_STR + out) = pack_bf16x2_rne(v2, v3);
                }
            }
            asm volatile("bar.sync 1, 128;" ::: "memory");
            uint16_t* y16 = reinterpret_cast<uint16_t*>(y_raw) + static_cast<size_t>(m0) * n_rows + n0;
            const uint32_t col_u8 = (tid & 7u) << 4;
            const uint32_t row_b = tid >> 3;
            #pragma unroll
            for (uint32_t it = 0u; it < 8u; ++it) {
                const uint32_t rr = row_b + it * 16u;
                const uint4* sp = reinterpret_cast<const uint4*>(s_out + rr * S_STR + col_u8);
                st_st_cs_256(y16 + static_cast<size_t>(rr) * n_rows + col_u8, sp[0], sp[1]);
            }
            return;
        }
    }
    #pragma unroll
    for (uint32_t r = 0u; r < TR; ++r) {
        const uint32_t row_lo = r * 16u + g;
        const uint32_t row_hi = row_lo + 8u;
        const float xs_lo = (IS_FP8 && row_lo < rows_blk) ? a_scales[m0 + row_lo] : 1.0f;
        const float xs_hi = (IS_FP8 && row_hi < rows_blk) ? a_scales[m0 + row_hi] : 1.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < TN; ++j) {
            const uint32_t out = warp * (TN * 8u) + j * 8u + 2u * t;
            if (out >= outs_blk) continue;
            const bool two = out + 1u < outs_blk;
            if (row_lo < rows_blk) {
                float v0 = IS_FP8 ? c[r][j][0] * (sc0[j] * xs_lo) : c[r][j][0];
                float v1 = two ? (IS_FP8 ? c[r][j][1] * (sc1[j] * xs_lo) : c[r][j][1]) : 0.0f;
                if constexpr (CLAMPED_RELU2) {
                    v0 = tma_clamped_relu2(v0, clamp_scale);
                    if (two) v1 = tma_clamped_relu2(v1, clamp_scale);
                }
                tma_store_pair_cs<OUT_BF16>(
                    y_raw,
                    static_cast<size_t>(m0 + row_lo) * n_rows + n0 + out,
                    two, pair_aligned, v0, v1
                );
            }
            if (row_hi < rows_blk) {
                float v2 = IS_FP8 ? c[r][j][2] * (sc0[j] * xs_hi) : c[r][j][2];
                float v3 = two ? (IS_FP8 ? c[r][j][3] * (sc1[j] * xs_hi) : c[r][j][3]) : 0.0f;
                if constexpr (CLAMPED_RELU2) {
                    v2 = tma_clamped_relu2(v2, clamp_scale);
                    if (two) v3 = tma_clamped_relu2(v3, clamp_scale);
                }
                tma_store_pair_cs<OUT_BF16>(
                    y_raw,
                    static_cast<size_t>(m0 + row_hi) * n_rows + n0 + out,
                    two, pair_aligned, v2, v3
                );
            }
        }
    }
    }
}

#endif // __CUDA_ARCH__ >= 1200

// ---------------------------------------------------------------------------
// Public entry points (sm_120a / sm_121a):
//   Grid:  (ceil(n_rows / 128), ceil(m_rows / 128), 1)  OR  (ceil(n_rows/128)*ceil(m_rows/128), 1, 1)
//   Block: 160  (4 MMA consumer warps + 1 TMA producer warp)
//   SMEM:  49200 bytes  (set CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 49200)
//   Param order: tma_a [128B], tma_b [128B] FIRST for guaranteed 128B alignment in .param space!
// ---------------------------------------------------------------------------

// BF16 -> FP32
extern "C" __global__ __launch_bounds__(160, 2) void smalltide_gemm_bf16_tma(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    float* __restrict__ y,
    uint32_t m_rows,
    uint32_t n_rows,
    uint32_t k_cols
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    gemm_tma_ws_128x128_impl<false, false, false, 8u>(
        &tma_a, &tma_b, y, nullptr, nullptr, m_rows, n_rows, k_cols
    );
#endif
}

// BF16 -> BF16
extern "C" __global__ __launch_bounds__(160, 2) void smalltide_gemm_bf16_tma_bf16(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    uint16_t* __restrict__ y,
    uint32_t m_rows,
    uint32_t n_rows,
    uint32_t k_cols
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    gemm_tma_ws_128x128_impl<false, true, false, 8u>(
        &tma_a, &tma_b, y, nullptr, nullptr, m_rows, n_rows, k_cols
    );
#endif
}

// BF16 -> ClampedReLU^2 -> BF16
extern "C" __global__ __launch_bounds__(160, 2) void smalltide_gemm_bf16_tma_clamped_relu2_bf16(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    uint16_t* __restrict__ y,
    uint32_t m_rows,
    uint32_t n_rows,
    uint32_t k_cols,
    float clamp_scale
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    gemm_tma_ws_128x128_impl<false, true, true, 8u>(
        &tma_a, &tma_b, y, nullptr, nullptr, m_rows, n_rows, k_cols, clamp_scale
    );
#endif
}

// FP8 E4M3 -> FP32
extern "C" __global__ __launch_bounds__(160, 2) void smalltide_gemm_fp8_tma(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    float* __restrict__ y,
    const float* __restrict__ a_scales,
    const float* __restrict__ b_scales,
    uint32_t m_rows,
    uint32_t n_rows,
    uint32_t k_cols
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    gemm_tma_ws_128x128_impl<true, false, false, 4u>(
        &tma_a, &tma_b, y, a_scales, b_scales, m_rows, n_rows, k_cols
    );
#endif
}

// FP8 E4M3 -> BF16
extern "C" __global__ __launch_bounds__(160, 2) void smalltide_gemm_fp8_tma_bf16(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    uint16_t* __restrict__ y,
    const float* __restrict__ a_scales,
    const float* __restrict__ b_scales,
    uint32_t m_rows,
    uint32_t n_rows,
    uint32_t k_cols
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    gemm_tma_ws_128x128_impl<true, true, false, 4u>(
        &tma_a, &tma_b, y, a_scales, b_scales, m_rows, n_rows, k_cols
    );
#endif
}

// FP8 E4M3 -> ClampedReLU^2 -> BF16
extern "C" __global__ __launch_bounds__(160, 2) void smalltide_gemm_fp8_tma_clamped_relu2_bf16(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    uint16_t* __restrict__ y,
    const float* __restrict__ a_scales,
    const float* __restrict__ b_scales,
    uint32_t m_rows,
    uint32_t n_rows,
    uint32_t k_cols,
    float clamp_scale
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    gemm_tma_ws_128x128_impl<true, true, true, 4u>(
        &tma_a, &tma_b, y, a_scales, b_scales, m_rows, n_rows, k_cols, clamp_scale
    );
#endif
}

// Wave 4B: FP8 E4M3 -> ClampedReLU^2 -> direct FP8 E4M3FN with exact bounded constant scale (clamp_scale^2 / 448)
extern "C" __global__ __launch_bounds__(160, 2) void smalltide_gemm_fp8_tma_clamped_relu2_fp8(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    uint8_t* __restrict__ y_fp8,
    float* __restrict__ y_scales,
    const float* __restrict__ a_scales,
    const float* __restrict__ b_scales,
    uint32_t m_rows,
    uint32_t n_rows,
    uint32_t k_cols,
    float clamp_scale
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    gemm_tma_ws_128x128_impl<true, false, true, 4u, true>(
        &tma_a, &tma_b, y_fp8, a_scales, b_scales, m_rows, n_rows, k_cols, clamp_scale, y_scales
    );
#endif
}

// ===========================================================================
// Wave 11B-2.3: Fused Multi-Segment (2..4) Blackwell TMA FP8 GEMM
//   - Single launch for [qkv, z, a, b] / [q, k, v, idx_qk] / [sg, su, router]
//   - 1 TMA producer warp (warp 4) + 4 MMA consumer warps (warps 0..3) = 160 thr
//   - ZERO __syncthreads() in K-loop, 8x B-fragment reuse, 2 CTAs/SM (49,200 B SMEM)
//   - First 5 params are 128B-aligned __grid_constant__ CUtensorMap descriptors!
// ===========================================================================
struct GemmFp8TmaMulti4Meta {
    uint64_t y_ptr[4];
    uint64_t s_ptr[4];
    uint32_t n_rows[4];
    uint32_t tile_n_start[4];
    uint32_t out_bf16[4];
    uint32_t n_segs;
    uint32_t total_n_tiles;
};

extern "C" __global__ __launch_bounds__(160, 2) void smalltide_gemm_fp8_tma_multi4(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b0,
    const __grid_constant__ CUtensorMap tma_b1,
    const __grid_constant__ CUtensorMap tma_b2,
    const __grid_constant__ CUtensorMap tma_b3,
    const float* __restrict__ a_scales,
    uint32_t m_rows,
    uint32_t k_cols,
    const __grid_constant__ GemmFp8TmaMulti4Meta meta
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr uint32_t BM = 128u;
    constexpr uint32_t BN = 128u;
    constexpr uint32_t BK_BYTES = 64u;
    constexpr uint32_t STAGES = 3u;
    constexpr uint32_t CONS_WARPS = 4u;
    constexpr uint32_t TR = 8u;
    constexpr uint32_t TN = 4u;
    constexpr uint32_t K_SUBS = 2u;
    constexpr uint32_t SA_BYTES = BM * BK_BYTES;
    constexpr uint32_t SB_BYTES = BN * BK_BYTES;
    constexpr uint32_t STAGE_BYTES = SA_BYTES + SB_BYTES;
    constexpr uint32_t GROUP_N = 4u;

    // Global GROUP_M CTA swizzle across all segments so every segment shares the same L2-hot M-strip of A!
    uint32_t gbx = blockIdx.x;
    uint32_t by = blockIdx.y;
    const uint32_t grid_n_all = gridDim.x;
    const uint32_t grid_m_all = gridDim.y;
    const uint32_t group_m = (grid_m_all >= 96u) ? 12u : 8u;
    if (grid_m_all > group_m && grid_n_all > 1u) {
        const uint32_t lin = by * grid_n_all + gbx;
        const uint32_t group_tiles = group_m * grid_n_all;
        const uint32_t grp = lin / group_tiles;
        const uint32_t rem = lin - grp * group_tiles;
        const uint32_t m0_grp = grp * group_m;
        const uint32_t gm = min(group_m, grid_m_all - m0_grp);
        gbx = rem / gm;
        by = m0_grp + (rem - gbx * gm);
    }
    uint32_t seg = 0u;
    if (meta.n_segs > 1u && gbx >= meta.tile_n_start[1]) seg = 1u;
    if (meta.n_segs > 2u && gbx >= meta.tile_n_start[2]) seg = 2u;
    if (meta.n_segs > 3u && gbx >= meta.tile_n_start[3]) seg = 3u;

    const uint32_t n_rows = (seg == 0u) ? meta.n_rows[0]
        : (seg == 1u) ? meta.n_rows[1]
        : (seg == 2u) ? meta.n_rows[2] : meta.n_rows[3];
    uint32_t bx = gbx - meta.tile_n_start[seg];

    const uint32_t m0 = by * BM;
    const uint32_t n0 = bx * BN;
    const uint32_t k_tiles = (k_cols + 63u) >> 6;
    if (m0 >= m_rows || n0 >= n_rows || k_tiles == 0u) return;

    extern __shared__ __align__(128) uint8_t tma_smem_buf[];
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(tma_smem_buf + STAGES * STAGE_BYTES);
    uint64_t* mbar_empty = mbar_full + STAGES;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (tid == 0u) {
        #pragma unroll
        for (uint32_t s = 0u; s < STAGES; ++s) {
            tma_mbar_init(&mbar_full[s], 1u);
            tma_mbar_init(&mbar_empty[s], CONS_WARPS);
        }
        tma_fence_mbar_init();
    }
    __syncthreads();

    if (warp == CONS_WARPS) {
        if (lane == 0u) {
            const int32_t cm = static_cast<int32_t>(m0);
            const int32_t cn = static_cast<int32_t>(n0);
            uint32_t stg = 0u;
            uint32_t phase_empty = 0u;
            for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
                if (kt >= STAGES) {
                    tma_mbar_wait(&mbar_empty[stg], phase_empty);
                    if (stg == STAGES - 1u) phase_empty ^= 1u;
                }
                uint8_t* sa = tma_smem_buf + stg * STAGE_BYTES;
                uint8_t* sb = sa + SA_BYTES;
                tma_mbar_expect_tx(&mbar_full[stg], STAGE_BYTES);
                const int32_t ck = static_cast<int32_t>(kt * 64u);
                tma_load_2d(sa, &tma_a, ck, cm, &mbar_full[stg]);
                if (seg == 0u) {
                    tma_load_2d(sb, &tma_b0, ck, cn, &mbar_full[stg]);
                } else if (seg == 1u) {
                    tma_load_2d(sb, &tma_b1, ck, cn, &mbar_full[stg]);
                } else if (seg == 2u) {
                    tma_load_2d(sb, &tma_b2, ck, cn, &mbar_full[stg]);
                } else {
                    tma_load_2d(sb, &tma_b3, ck, cn, &mbar_full[stg]);
                }
                if (++stg == STAGES) stg = 0u;
            }
        }
        return;
    }

    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    const uint32_t a_lane_row = lane & 15u;
    const uint32_t a_lane_c = lane >> 4;
    const uint32_t b_lane_row = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t b_lane_c = (lane >> 3) & 1u;

    uint32_t a_off[TR];
    uint32_t a_swz[TR];
    #pragma unroll
    for (uint32_t r = 0u; r < TR; ++r) {
        uint32_t ar = r * 16u + a_lane_row;
        a_off[r] = ar * BK_BYTES;
        a_swz[r] = (ar >> 1) & 3u;
    }
    uint32_t b_off[TN / 2u];
    uint32_t b_swz[TN / 2u];
    #pragma unroll
    for (uint32_t jp = 0u; jp < TN / 2u; ++jp) {
        uint32_t br = warp * (TN * 8u) + jp * 16u + b_lane_row;
        b_off[jp] = br * BK_BYTES;
        b_swz[jp] = (br >> 1) & 3u;
    }

    float c[TR][TN][4];
    #pragma unroll
    for (uint32_t r = 0u; r < TR; ++r) {
        #pragma unroll
        for (uint32_t j = 0u; j < TN; ++j) {
            c[r][j][0] = 0.0f; c[r][j][1] = 0.0f; c[r][j][2] = 0.0f; c[r][j][3] = 0.0f;
        }
    }

    const uint32_t smem_base = tma_smem_addr(tma_smem_buf);
    uint32_t stg = 0u;
    uint32_t phase_full = 0u;

    for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
        tma_mbar_wait(&mbar_full[stg], phase_full);
        const uint32_t sa_base = smem_base + stg * STAGE_BYTES;
        const uint32_t sb_base = sa_base + SA_BYTES;

        #pragma unroll
        for (uint32_t ks = 0u; ks < K_SUBS; ++ks) {
            uint32_t b0_r[TN], b1_r[TN];
            const uint32_t cb = ks * 2u;
            #pragma unroll
            for (uint32_t jp = 0u; jp < TN / 2u; ++jp) {
                uint32_t bc = (cb + b_lane_c) ^ b_swz[jp];
                tma_ldmatrix_x4(b0_r[jp * 2u], b1_r[jp * 2u],
                                b0_r[jp * 2u + 1u], b1_r[jp * 2u + 1u],
                                sb_base + b_off[jp] + (bc << 4));
            }
            #pragma unroll
            for (uint32_t r = 0u; r < TR; ++r) {
                uint32_t a0, a1, a2, a3;
                uint32_t ac = (cb + a_lane_c) ^ a_swz[r];
                tma_ldmatrix_x4(a0, a1, a2, a3, sa_base + a_off[r] + (ac << 4));
                #pragma unroll
                for (uint32_t j = 0u; j < TN; ++j) {
                    tma_mma_fp8(c[r][j][0], c[r][j][1], c[r][j][2], c[r][j][3],
                                a0, a1, a2, a3, b0_r[j], b1_r[j]);
                }
            }
        }

        if (lane == 0u) tma_mbar_arrive(&mbar_empty[stg]);
        if (++stg == STAGES) { stg = 0u; phase_full ^= 1u; }
    }

    uint64_t y_addr = (seg == 0u) ? meta.y_ptr[0]
        : (seg == 1u) ? meta.y_ptr[1]
        : (seg == 2u) ? meta.y_ptr[2] : meta.y_ptr[3];
    uint64_t s_addr = (seg == 0u) ? meta.s_ptr[0]
        : (seg == 1u) ? meta.s_ptr[1]
        : (seg == 2u) ? meta.s_ptr[2] : meta.s_ptr[3];
    uint32_t bf_flag = (seg == 0u) ? meta.out_bf16[0]
        : (seg == 1u) ? meta.out_bf16[1]
        : (seg == 2u) ? meta.out_bf16[2] : meta.out_bf16[3];
    void* y_raw = reinterpret_cast<void*>(y_addr);
    const float* b_scales = reinterpret_cast<const float*>(s_addr);
    const bool out_bf16 = (bf_flag != 0u);
    const uint32_t rows_blk = min(BM, m_rows - m0);
    const uint32_t outs_blk = min(BN, n_rows - n0);
    const bool pair_aligned = ((n_rows & 1u) == 0u) && ((n0 & 1u) == 0u)
        && ((reinterpret_cast<uintptr_t>(y_raw) & (out_bf16 ? 3u : 7u)) == 0u);

    float sc0[TN], sc1[TN];
    #pragma unroll
    for (uint32_t j = 0u; j < TN; ++j) {
        uint32_t out = warp * (TN * 8u) + j * 8u + 2u * t;
        sc0[j] = (out < outs_blk) ? b_scales[n0 + out] : 0.0f;
        sc1[j] = (out + 1u < outs_blk) ? b_scales[n0 + out + 1u] : 0.0f;
    }

    #pragma unroll
    for (uint32_t r = 0u; r < TR; ++r) {
        const uint32_t row_lo = r * 16u + g;
        const uint32_t row_hi = row_lo + 8u;
        const float xs_lo = (row_lo < rows_blk) ? a_scales[m0 + row_lo] : 1.0f;
        const float xs_hi = (row_hi < rows_blk) ? a_scales[m0 + row_hi] : 1.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < TN; ++j) {
            const uint32_t out = warp * (TN * 8u) + j * 8u + 2u * t;
            if (out >= outs_blk) continue;
            const bool two = out + 1u < outs_blk;
            if (row_lo < rows_blk) {
                float v0 = c[r][j][0] * (sc0[j] * xs_lo);
                float v1 = two ? (c[r][j][1] * (sc1[j] * xs_lo)) : 0.0f;
                size_t idx = static_cast<size_t>(m0 + row_lo) * n_rows + n0 + out;
                if (out_bf16) {
                    tma_store_pair_cs<true>(y_raw, idx, two, pair_aligned, v0, v1);
                } else {
                    tma_store_pair_cs<false>(y_raw, idx, two, pair_aligned, v0, v1);
                }
            }
            if (row_hi < rows_blk) {
                float v2 = c[r][j][2] * (sc0[j] * xs_hi);
                float v3 = two ? (c[r][j][3] * (sc1[j] * xs_hi)) : 0.0f;
                size_t idx = static_cast<size_t>(m0 + row_hi) * n_rows + n0 + out;
                if (out_bf16) {
                    tma_store_pair_cs<true>(y_raw, idx, two, pair_aligned, v2, v3);
                } else {
                    tma_store_pair_cs<false>(y_raw, idx, two, pair_aligned, v2, v3);
                }
            }
        }
    }
#endif
}


// Wave 11C.3: smalltide_gemm_fp8_tma_multi4_db — inline a_off/b_off & constant swz
// frees ~16 regs (167 -> ~151) enabling 2-way A-register double-buffering at REG <= 168 (STACK:0, LOCAL:0)!
extern "C" __global__ __launch_bounds__(160, 2) void smalltide_gemm_fp8_tma_multi4_db(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b0,
    const __grid_constant__ CUtensorMap tma_b1,
    const __grid_constant__ CUtensorMap tma_b2,
    const __grid_constant__ CUtensorMap tma_b3,
    const float* __restrict__ a_scales,
    uint32_t m_rows,
    uint32_t k_cols,
    const __grid_constant__ GemmFp8TmaMulti4Meta meta
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr uint32_t BM = 128u;
    constexpr uint32_t BN = 128u;
    constexpr uint32_t BK_BYTES = 64u;
    constexpr uint32_t STAGES = 3u;
    constexpr uint32_t CONS_WARPS = 4u;
    constexpr uint32_t TR = 8u;
    constexpr uint32_t TN = 4u;
    constexpr uint32_t K_SUBS = 2u;
    constexpr uint32_t SA_BYTES = BM * BK_BYTES;
    constexpr uint32_t SB_BYTES = BN * BK_BYTES;
    constexpr uint32_t STAGE_BYTES = SA_BYTES + SB_BYTES;
    constexpr uint32_t GROUP_N = 4u;

    // Global GROUP_M CTA swizzle across all segments so every segment shares the same L2-hot M-strip of A!
    uint32_t gbx = blockIdx.x;
    uint32_t by = blockIdx.y;
    const uint32_t grid_n_all = gridDim.x;
    const uint32_t grid_m_all = gridDim.y;
    const uint32_t group_m = (grid_m_all >= 96u) ? 12u : 8u;
    if (grid_m_all > group_m && grid_n_all > 1u) {
        const uint32_t lin = by * grid_n_all + gbx;
        const uint32_t group_tiles = group_m * grid_n_all;
        const uint32_t grp = lin / group_tiles;
        const uint32_t rem = lin - grp * group_tiles;
        const uint32_t m0_grp = grp * group_m;
        const uint32_t gm = min(group_m, grid_m_all - m0_grp);
        gbx = rem / gm;
        by = m0_grp + (rem - gbx * gm);
    }
    uint32_t seg = 0u;
    if (meta.n_segs > 1u && gbx >= meta.tile_n_start[1]) seg = 1u;
    if (meta.n_segs > 2u && gbx >= meta.tile_n_start[2]) seg = 2u;
    if (meta.n_segs > 3u && gbx >= meta.tile_n_start[3]) seg = 3u;

    const uint32_t n_rows = (seg == 0u) ? meta.n_rows[0]
        : (seg == 1u) ? meta.n_rows[1]
        : (seg == 2u) ? meta.n_rows[2] : meta.n_rows[3];
    uint32_t bx = gbx - meta.tile_n_start[seg];

    const uint32_t m0 = by * BM;
    const uint32_t n0 = bx * BN;
    const uint32_t k_tiles = (k_cols + 63u) >> 6;
    if (m0 >= m_rows || n0 >= n_rows || k_tiles == 0u) return;

    extern __shared__ __align__(128) uint8_t tma_smem_buf[];
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(tma_smem_buf + STAGES * STAGE_BYTES);
    uint64_t* mbar_empty = mbar_full + STAGES;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (tid == 0u) {
        #pragma unroll
        for (uint32_t s = 0u; s < STAGES; ++s) {
            tma_mbar_init(&mbar_full[s], 1u);
            tma_mbar_init(&mbar_empty[s], CONS_WARPS);
        }
        tma_fence_mbar_init();
    }
    __syncthreads();

    if (warp == CONS_WARPS) {
        if (lane == 0u) {
            const int32_t cm = static_cast<int32_t>(m0);
            const int32_t cn = static_cast<int32_t>(n0);
            uint32_t stg = 0u;
            uint32_t phase_empty = 0u;
            for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
                if (kt >= STAGES) {
                    tma_mbar_wait(&mbar_empty[stg], phase_empty);
                    if (stg == STAGES - 1u) phase_empty ^= 1u;
                }
                uint8_t* sa = tma_smem_buf + stg * STAGE_BYTES;
                uint8_t* sb = sa + SA_BYTES;
                tma_mbar_expect_tx(&mbar_full[stg], STAGE_BYTES);
                const int32_t ck = static_cast<int32_t>(kt * 64u);
                tma_load_2d(sa, &tma_a, ck, cm, &mbar_full[stg]);
                if (seg == 0u) {
                    tma_load_2d(sb, &tma_b0, ck, cn, &mbar_full[stg]);
                } else if (seg == 1u) {
                    tma_load_2d(sb, &tma_b1, ck, cn, &mbar_full[stg]);
                } else if (seg == 2u) {
                    tma_load_2d(sb, &tma_b2, ck, cn, &mbar_full[stg]);
                } else {
                    tma_load_2d(sb, &tma_b3, ck, cn, &mbar_full[stg]);
                }
                if (++stg == STAGES) stg = 0u;
            }
        }
        return;
    }

    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    const uint32_t a_lane_row = lane & 15u;
    const uint32_t a_lane_c = lane >> 4;
    const uint32_t b_lane_row = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t b_lane_c = (lane >> 3) & 1u;
    // Inline offset & swizzle constants (16 regs freed vs precomputed arrays!).
    const uint32_t a_off0 = a_lane_row * BK_BYTES;
    const uint32_t a_swz0 = (a_lane_row >> 1) & 3u;
    const uint32_t b_off0 = (warp * (TN * 8u) + b_lane_row) * BK_BYTES;
    const uint32_t b_swz0 = (b_lane_row >> 1) & 3u;

    float c[TR][TN][4];
    #pragma unroll
    for (uint32_t r = 0u; r < TR; ++r) {
        #pragma unroll
        for (uint32_t j = 0u; j < TN; ++j) {
            c[r][j][0] = 0.0f; c[r][j][1] = 0.0f; c[r][j][2] = 0.0f; c[r][j][3] = 0.0f;
        }
    }

    const uint32_t smem_base = tma_smem_addr(tma_smem_buf);
    uint32_t stg = 0u;
    uint32_t phase_full = 0u;

    for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
        tma_mbar_wait(&mbar_full[stg], phase_full);
        const uint32_t sa_base = smem_base + stg * STAGE_BYTES;
        const uint32_t sb_base = sa_base + SA_BYTES;

        #pragma unroll
        for (uint32_t ks = 0u; ks < K_SUBS; ++ks) {
            uint32_t b0_r[TN], b1_r[TN];
            const uint32_t cb = ks * 2u;
            const uint32_t ac = (cb + a_lane_c) ^ a_swz0;
            const uint32_t bc = (cb + b_lane_c) ^ b_swz0;
            const uint32_t sa_k = sa_base + a_off0 + (ac << 4);
            const uint32_t sb_k = sb_base + b_off0 + (bc << 4);

            // Issue all B loads + A[r=0] upfront for immediate overlap
            tma_ldmatrix_x4(b0_r[0], b1_r[0], b0_r[1], b1_r[1], sb_k);
            tma_ldmatrix_x4(b0_r[2], b1_r[2], b0_r[3], b1_r[3], sb_k + 1024u);

            uint32_t a_cur[4], a_nxt[4];
            tma_ldmatrix_x4(a_cur[0], a_cur[1], a_cur[2], a_cur[3], sa_k);

            #pragma unroll
            for (uint32_t r = 0u; r < TR; ++r) {
                if (r + 1u < TR) {
                    tma_ldmatrix_x4(a_nxt[0], a_nxt[1], a_nxt[2], a_nxt[3], sa_k + (r + 1u) * 1024u);
                }
                #pragma unroll
                for (uint32_t j = 0u; j < TN; ++j) {
                    tma_mma_fp8(c[r][j][0], c[r][j][1], c[r][j][2], c[r][j][3],
                                a_cur[0], a_cur[1], a_cur[2], a_cur[3], b0_r[j], b1_r[j]);
                }
                if (r + 1u < TR) {
                    a_cur[0] = a_nxt[0]; a_cur[1] = a_nxt[1];
                    a_cur[2] = a_nxt[2]; a_cur[3] = a_nxt[3];
                }
            }
        }

        if (lane == 0u) tma_mbar_arrive(&mbar_empty[stg]);
        if (++stg == STAGES) { stg = 0u; phase_full ^= 1u; }
    }

    uint64_t y_addr = (seg == 0u) ? meta.y_ptr[0]
        : (seg == 1u) ? meta.y_ptr[1]
        : (seg == 2u) ? meta.y_ptr[2] : meta.y_ptr[3];
    uint64_t s_addr = (seg == 0u) ? meta.s_ptr[0]
        : (seg == 1u) ? meta.s_ptr[1]
        : (seg == 2u) ? meta.s_ptr[2] : meta.s_ptr[3];
    uint32_t bf_flag = (seg == 0u) ? meta.out_bf16[0]
        : (seg == 1u) ? meta.out_bf16[1]
        : (seg == 2u) ? meta.out_bf16[2] : meta.out_bf16[3];
    void* y_raw = reinterpret_cast<void*>(y_addr);
    const float* b_scales = reinterpret_cast<const float*>(s_addr);
    const bool out_bf16 = (bf_flag != 0u);
    const uint32_t rows_blk = min(BM, m_rows - m0);
    const uint32_t outs_blk = min(BN, n_rows - n0);
    const bool pair_aligned = ((n_rows & 1u) == 0u) && ((n0 & 1u) == 0u)
        && ((reinterpret_cast<uintptr_t>(y_raw) & (out_bf16 ? 3u : 7u)) == 0u);

    float sc0[TN], sc1[TN];
    #pragma unroll
    for (uint32_t j = 0u; j < TN; ++j) {
        uint32_t out = warp * (TN * 8u) + j * 8u + 2u * t;
        sc0[j] = (out < outs_blk) ? b_scales[n0 + out] : 0.0f;
        sc1[j] = (out + 1u < outs_blk) ? b_scales[n0 + out + 1u] : 0.0f;
    }

    // Wave 22A: Coalesced 256-bit STG.E.EF.ENL2.256 epilogue via dead tma_smem_buf (128x136 BF16 = 34,816 B <= 49,152 B).
    // Zero bank conflicts on SMEM write (stride 68 words -> g=0..7, t=0..3 hit all 32 banks!), 100% bit-exact!
    if (out_bf16 && rows_blk == BM && outs_blk == BN
        && ((n_rows & 15u) == 0u) && ((n0 & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(y_raw) & 31u) == 0u)) {
        asm volatile("bar.sync 1, 128;" ::: "memory");
        uint16_t* s_out = reinterpret_cast<uint16_t*>(tma_smem_buf);
        constexpr uint32_t S_STR = 136u;
        #pragma unroll
        for (uint32_t r = 0u; r < TR; ++r) {
            const uint32_t row_lo = r * 16u + g;
            const uint32_t row_hi = row_lo + 8u;
            const float xs_lo = a_scales[m0 + row_lo];
            const float xs_hi = a_scales[m0 + row_hi];
            #pragma unroll
            for (uint32_t j = 0u; j < TN; ++j) {
                const uint32_t out = warp * (TN * 8u) + j * 8u + 2u * t;
                *reinterpret_cast<uint32_t*>(s_out + row_lo * S_STR + out) =
                    pack_bf16x2_rne(c[r][j][0] * (sc0[j] * xs_lo), c[r][j][1] * (sc1[j] * xs_lo));
                *reinterpret_cast<uint32_t*>(s_out + row_hi * S_STR + out) =
                    pack_bf16x2_rne(c[r][j][2] * (sc0[j] * xs_hi), c[r][j][3] * (sc1[j] * xs_hi));
            }
        }
        asm volatile("bar.sync 1, 128;" ::: "memory");
        uint16_t* y16 = reinterpret_cast<uint16_t*>(y_raw) + static_cast<size_t>(m0) * n_rows + n0;
        const uint32_t col_u8 = (tid & 7u) << 4;
        const uint32_t row_b = tid >> 3;
        #pragma unroll
        for (uint32_t it = 0u; it < 8u; ++it) {
            const uint32_t rr = row_b + it * 16u;
            const uint4* sp = reinterpret_cast<const uint4*>(s_out + rr * S_STR + col_u8);
            st_st_cs_256(y16 + static_cast<size_t>(rr) * n_rows + col_u8, sp[0], sp[1]);
        }
        return;
    }
    #pragma unroll
    for (uint32_t r = 0u; r < TR; ++r) {
        const uint32_t row_lo = r * 16u + g;
        const uint32_t row_hi = row_lo + 8u;
        const float xs_lo = (row_lo < rows_blk) ? a_scales[m0 + row_lo] : 1.0f;
        const float xs_hi = (row_hi < rows_blk) ? a_scales[m0 + row_hi] : 1.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < TN; ++j) {
            const uint32_t out = warp * (TN * 8u) + j * 8u + 2u * t;
            if (out >= outs_blk) continue;
            const bool two = out + 1u < outs_blk;
            if (row_lo < rows_blk) {
                float v0 = c[r][j][0] * (sc0[j] * xs_lo);
                float v1 = two ? (c[r][j][1] * (sc1[j] * xs_lo)) : 0.0f;
                size_t idx = static_cast<size_t>(m0 + row_lo) * n_rows + n0 + out;
                if (out_bf16) {
                    tma_store_pair_cs<true>(y_raw, idx, two, pair_aligned, v0, v1);
                } else {
                    tma_store_pair_cs<false>(y_raw, idx, two, pair_aligned, v0, v1);
                }
            }
            if (row_hi < rows_blk) {
                float v2 = c[r][j][2] * (sc0[j] * xs_hi);
                float v3 = two ? (c[r][j][3] * (sc1[j] * xs_hi)) : 0.0f;
                size_t idx = static_cast<size_t>(m0 + row_hi) * n_rows + n0 + out;
                if (out_bf16) {
                    tma_store_pair_cs<true>(y_raw, idx, two, pair_aligned, v2, v3);
                } else {
                    tma_store_pair_cs<false>(y_raw, idx, two, pair_aligned, v2, v3);
                }
            }
        }
    }
#endif
}


// Wave 25C.2: BM=128, BN=64, STAGES=4 (49,216 B dynamic SMEM -> 2 CTAs/SM) + dead-warp skip
// for skinny multi-GEMMs (e.g. HC down + inject: N=256+4 or 268+4, K=8192).
// Cuts active Wave-0 M working set below 24 MiB L2 (19.9 MB vs 33.55 MB), halves wasted
// columns on tail segments, deepens TMA pipeline 3->4 stages, and frees Tensor Core slots
// from inactive warps — 100% 0-ULP bit-exact with smalltide_gemm_fp8_tma_multi4_db.
extern "C" __global__ __launch_bounds__(160, 2) void smalltide_gemm_fp8_tma_multi4_bn64(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b0,
    const __grid_constant__ CUtensorMap tma_b1,
    const __grid_constant__ CUtensorMap tma_b2,
    const __grid_constant__ CUtensorMap tma_b3,
    const float* __restrict__ a_scales,
    uint32_t m_rows,
    uint32_t k_cols,
    const __grid_constant__ GemmFp8TmaMulti4Meta meta
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr uint32_t BM = 128u;
    constexpr uint32_t BN = 64u;
    constexpr uint32_t BK_BYTES = 64u;
    constexpr uint32_t STAGES = 4u;
    constexpr uint32_t CONS_WARPS = 4u;
    constexpr uint32_t TR = 8u;
    constexpr uint32_t TN = 2u;
    constexpr uint32_t SA_BYTES = BM * BK_BYTES;        //  8,192 B
    constexpr uint32_t SB_BYTES = BN * BK_BYTES;        //  4,096 B
    constexpr uint32_t STAGE_BYTES = SA_BYTES + SB_BYTES; // 12,288 B -> 4 * 12,288 + 64 = 49,216 B

    uint32_t gbx = blockIdx.x;
    uint32_t seg = 0u;
    if (meta.n_segs > 1u && gbx >= meta.tile_n_start[1]) seg = 1u;
    if (meta.n_segs > 2u && gbx >= meta.tile_n_start[2]) seg = 2u;
    if (meta.n_segs > 3u && gbx >= meta.tile_n_start[3]) seg = 3u;

    const uint32_t n_rows = (seg == 0u) ? meta.n_rows[0]
        : (seg == 1u) ? meta.n_rows[1]
        : (seg == 2u) ? meta.n_rows[2] : meta.n_rows[3];
    const uint32_t bx = gbx - meta.tile_n_start[seg];
    const uint32_t by = blockIdx.y;
    const uint32_t m0 = by * BM;
    const uint32_t n0 = bx * BN;
    const uint32_t k_tiles = (k_cols + 63u) >> 6;
    if (m0 >= m_rows || n0 >= n_rows || k_tiles == 0u) return;

    const uint32_t outs_blk = min(BN, n_rows - n0);
    const uint32_t active_warps = min(CONS_WARPS, (outs_blk + (TN * 8u) - 1u) / (TN * 8u));

    extern __shared__ __align__(128) uint8_t tma_smem_buf[];
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(tma_smem_buf + STAGES * STAGE_BYTES);
    uint64_t* mbar_empty = mbar_full + STAGES;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    if (tid == 0u) {
        #pragma unroll
        for (uint32_t s = 0u; s < STAGES; ++s) {
            tma_mbar_init(&mbar_full[s], 1u);
            tma_mbar_init(&mbar_empty[s], active_warps);
        }
        tma_fence_mbar_init();
    }
    __syncthreads();

    if (warp == CONS_WARPS) {
        if (lane == 0u) {
            const int32_t cm = static_cast<int32_t>(m0), cn = static_cast<int32_t>(n0);
            uint32_t stg = 0u, phase_empty = 0u;
            for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
                if (kt >= STAGES) {
                    tma_mbar_wait(&mbar_empty[stg], phase_empty);
                    if (stg == STAGES - 1u) phase_empty ^= 1u;
                }
                uint8_t* sa = tma_smem_buf + stg * STAGE_BYTES;
                uint8_t* sb = sa + SA_BYTES;
                tma_mbar_expect_tx(&mbar_full[stg], STAGE_BYTES);
                const int32_t ck = static_cast<int32_t>(kt * 64u);
                tma_load_2d(sa, &tma_a, ck, cm, &mbar_full[stg]);
                if (seg == 0u) tma_load_2d(sb, &tma_b0, ck, cn, &mbar_full[stg]);
                else if (seg == 1u) tma_load_2d(sb, &tma_b1, ck, cn, &mbar_full[stg]);
                else if (seg == 2u) tma_load_2d(sb, &tma_b2, ck, cn, &mbar_full[stg]);
                else tma_load_2d(sb, &tma_b3, ck, cn, &mbar_full[stg]);
                if (++stg == STAGES) stg = 0u;
            }
        }
        return;
    }
    if (warp >= active_warps) return;

    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t a_lane_row = lane & 15u, a_lane_c = lane >> 4;
    const uint32_t b_lane_row = ((lane >> 4) * 8u) + (lane & 7u), b_lane_c = (lane >> 3) & 1u;
    const uint32_t a_off0 = a_lane_row * BK_BYTES, a_swz0 = (a_lane_row >> 1) & 3u;
    const uint32_t b_off0 = (warp * (TN * 8u) + b_lane_row) * BK_BYTES, b_swz0 = (b_lane_row >> 1) & 3u;

    float c[TR][TN][4];
    #pragma unroll
    for (uint32_t r = 0u; r < TR; ++r)
        #pragma unroll
        for (uint32_t j = 0u; j < TN; ++j)
            c[r][j][0] = c[r][j][1] = c[r][j][2] = c[r][j][3] = 0.0f;

    const uint32_t smem_base = tma_smem_addr(tma_smem_buf);
    uint32_t stg = 0u, phase_full = 0u;

    for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
        tma_mbar_wait(&mbar_full[stg], phase_full);
        const uint32_t sa_base = smem_base + stg * STAGE_BYTES;
        const uint32_t sb_base = sa_base + SA_BYTES;
        #pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            uint32_t b0_r[TN], b1_r[TN];
            const uint32_t cb = ks * 2u;
            const uint32_t sa_k = sa_base + a_off0 + (((cb + a_lane_c) ^ a_swz0) << 4);
            const uint32_t sb_k = sb_base + b_off0 + (((cb + b_lane_c) ^ b_swz0) << 4);
            tma_ldmatrix_x4(b0_r[0], b1_r[0], b0_r[1], b1_r[1], sb_k);

            uint32_t a_cur[4], a_nxt[4];
            tma_ldmatrix_x4(a_cur[0], a_cur[1], a_cur[2], a_cur[3], sa_k);
            #pragma unroll
            for (uint32_t r = 0u; r < TR; ++r) {
                if (r + 1u < TR) tma_ldmatrix_x4(a_nxt[0], a_nxt[1], a_nxt[2], a_nxt[3], sa_k + (r + 1u) * 1024u);
                #pragma unroll
                for (uint32_t j = 0u; j < TN; ++j)
                    tma_mma_fp8(c[r][j][0], c[r][j][1], c[r][j][2], c[r][j][3],
                                a_cur[0], a_cur[1], a_cur[2], a_cur[3], b0_r[j], b1_r[j]);
                if (r + 1u < TR) {
                    a_cur[0] = a_nxt[0]; a_cur[1] = a_nxt[1]; a_cur[2] = a_nxt[2]; a_cur[3] = a_nxt[3];
                }
            }
        }
        if (lane == 0u) tma_mbar_arrive(&mbar_empty[stg]);
        if (++stg == STAGES) { stg = 0u; phase_full ^= 1u; }
    }

    uint64_t y_addr = (seg == 0u) ? meta.y_ptr[0] : (seg == 1u) ? meta.y_ptr[1] : (seg == 2u) ? meta.y_ptr[2] : meta.y_ptr[3];
    uint64_t s_addr = (seg == 0u) ? meta.s_ptr[0] : (seg == 1u) ? meta.s_ptr[1] : (seg == 2u) ? meta.s_ptr[2] : meta.s_ptr[3];
    uint32_t bf_flag = (seg == 0u) ? meta.out_bf16[0] : (seg == 1u) ? meta.out_bf16[1] : (seg == 2u) ? meta.out_bf16[2] : meta.out_bf16[3];
    void* y_raw = reinterpret_cast<void*>(y_addr);
    const float* b_scales = reinterpret_cast<const float*>(s_addr);
    const bool out_bf16 = (bf_flag != 0u);
    const uint32_t rows_blk = min(BM, m_rows - m0);
    const bool pair_aligned = ((n_rows & 1u) == 0u) && ((n0 & 1u) == 0u)
        && ((reinterpret_cast<uintptr_t>(y_raw) & (out_bf16 ? 3u : 7u)) == 0u);

    float sc0[TN], sc1[TN];
    #pragma unroll
    for (uint32_t j = 0u; j < TN; ++j) {
        uint32_t out = warp * (TN * 8u) + j * 8u + 2u * t;
        sc0[j] = (out < outs_blk) ? b_scales[n0 + out] : 0.0f;
        sc1[j] = (out + 1u < outs_blk) ? b_scales[n0 + out + 1u] : 0.0f;
    }

    #pragma unroll
    for (uint32_t r = 0u; r < TR; ++r) {
        const uint32_t row_lo = r * 16u + g, row_hi = row_lo + 8u;
        const float xs_lo = (row_lo < rows_blk) ? a_scales[m0 + row_lo] : 1.0f;
        const float xs_hi = (row_hi < rows_blk) ? a_scales[m0 + row_hi] : 1.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < TN; ++j) {
            const uint32_t out = warp * (TN * 8u) + j * 8u + 2u * t;
            if (out >= outs_blk) continue;
            const bool two = out + 1u < outs_blk;
            if (row_lo < rows_blk) {
                size_t idx = static_cast<size_t>(m0 + row_lo) * n_rows + n0 + out;
                if (out_bf16) tma_store_pair_cs<true>(y_raw, idx, two, pair_aligned, c[r][j][0] * (sc0[j] * xs_lo), two ? c[r][j][1] * (sc1[j] * xs_lo) : 0.0f);
                else          tma_store_pair_cs<false>(y_raw, idx, two, pair_aligned, c[r][j][0] * (sc0[j] * xs_lo), two ? c[r][j][1] * (sc1[j] * xs_lo) : 0.0f);
            }
            if (row_hi < rows_blk) {
                size_t idx = static_cast<size_t>(m0 + row_hi) * n_rows + n0 + out;
                if (out_bf16) tma_store_pair_cs<true>(y_raw, idx, two, pair_aligned, c[r][j][2] * (sc0[j] * xs_hi), two ? c[r][j][3] * (sc1[j] * xs_hi) : 0.0f);
                else          tma_store_pair_cs<false>(y_raw, idx, two, pair_aligned, c[r][j][2] * (sc0[j] * xs_hi), two ? c[r][j][3] * (sc1[j] * xs_hi) : 0.0f);
            }
        }
    }
#endif
}
