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
    float c = clamp_scale * tanhf(v / clamp_scale);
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
template <
    bool IS_FP8,
    bool OUT_BF16,
    bool CLAMPED_RELU2,
    uint32_t GROUP_N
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
    float clamp_scale = 16.0f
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
    uint32_t bx, by;
    const uint32_t lin = blockIdx.y * gridDim.x + blockIdx.x;
    if (grid_n > GROUP_N && grid_m > 1u) {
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

    uint32_t a_off[TR];
    uint32_t a_swz[TR];
    #pragma unroll
    for (uint32_t r = 0u; r < TR; ++r) {
        uint32_t ar = r * 16u + a_lane_row;
        a_off[r] = ar * BK_BYTES;
        a_swz[r] = (ar >> 1) & 3u; // CU_TENSOR_MAP_SWIZZLE_64B
    }
    uint32_t b_off[TN / 2u];
    uint32_t b_swz[TN / 2u];
    #pragma unroll
    for (uint32_t jp = 0u; jp < TN / 2u; ++jp) {
        uint32_t br = warp * (TN * 8u) + jp * 16u + b_lane_row;
        b_off[jp] = br * BK_BYTES;
        b_swz[jp] = (br >> 1) & 3u; // CU_TENSOR_MAP_SWIZZLE_64B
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

        uint32_t a0_r[K_SUBS][TR], a1_r[K_SUBS][TR], a2_r[K_SUBS][TR], a3_r[K_SUBS][TR];
        uint32_t b0_r[K_SUBS][TN], b1_r[K_SUBS][TN];

        auto load_k = [&](uint32_t ks) {
            const uint32_t cb = ks * 2u;
            #pragma unroll
            for (uint32_t r = 0u; r < TR; ++r) {
                uint32_t ac = (cb + a_lane_c) ^ a_swz[r];
                tma_ldmatrix_x4(a0_r[ks][r], a1_r[ks][r], a2_r[ks][r], a3_r[ks][r],
                                sa_base + a_off[r] + (ac << 4));
            }
            #pragma unroll
            for (uint32_t jp = 0u; jp < TN / 2u; ++jp) {
                uint32_t bc = (cb + b_lane_c) ^ b_swz[jp];
                tma_ldmatrix_x4(b0_r[ks][jp * 2u], b1_r[ks][jp * 2u],
                                b0_r[ks][jp * 2u + 1u], b1_r[ks][jp * 2u + 1u],
                                sb_base + b_off[jp] + (bc << 4));
            }
        };

        auto mma_k = [&](uint32_t ks) {
            #pragma unroll
            for (uint32_t r = 0u; r < TR; ++r) {
                #pragma unroll
                for (uint32_t j = 0u; j < TN; ++j) {
                    if constexpr (IS_FP8) {
                        tma_mma_fp8(c[r][j][0], c[r][j][1], c[r][j][2], c[r][j][3],
                                    a0_r[ks][r], a1_r[ks][r], a2_r[ks][r], a3_r[ks][r],
                                    b0_r[ks][j], b1_r[ks][j]);
                    } else {
                        tma_mma_bf16(c[r][j][0], c[r][j][1], c[r][j][2], c[r][j][3],
                                     a0_r[ks][r], a1_r[ks][r], a2_r[ks][r], a3_r[ks][r],
                                     b0_r[ks][j], b1_r[ks][j]);
                    }
                }
            }
        };

        load_k(0u);
        load_k(1u);
        mma_k(0u);
        mma_k(1u);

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
