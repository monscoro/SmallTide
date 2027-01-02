// SmallTide CUDA Blackwell (sm_120 / RTX 5070 Ti) Unified Kernel Translation Unit.
// Compiled offline by `build.rs` via: nvcc -cubin -O3 --use_fast_math -arch=sm_120
// Loaded dynamically at runtime through nvcuda.dll / libcuda.so.1 (cuModuleLoadData).

#include "cuda_compat.cuh"

// ---------------------------------------------------------------------------
// 1. No-op Kernel & RMSNorm
// ---------------------------------------------------------------------------
extern "C" __global__ void smalltide_noop(uint32_t* counter) {
    if (blockIdx.x == 0 && threadIdx.x == 0 && counter != nullptr) {
        counter[0] += 1u;
    }
}

extern "C" __global__ void smalltide_rmsnorm_f32(
    float* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ weight,
    uint32_t hidden,
    float eps
) {
    uint32_t row = blockIdx.x;
    const float* x_row = x + static_cast<size_t>(row) * hidden;
    float* o_row = out + static_cast<size_t>(row) * hidden;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid  = tid >> 5;
    uint32_t n_warps = blockDim.x >> 5;
    __shared__ float warp_sums[32];

    bool aligned4 = ((hidden & 3u) == 0u)
        && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(weight) & 15u) == 0u);
    st_pdl_wait();

    if (aligned4 && blockDim.x == 256u && hidden <= 4096u) {
        uint32_t h4 = hidden >> 2;
        const float4* px = reinterpret_cast<const float4*>(x_row);
        const float4* pw = reinterpret_cast<const float4*>(weight);
        float4* po = reinterpret_cast<float4*>(o_row);
        float4 vreg[4];
        float local_sq = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            uint32_t i = tid + k * 256u;
            if (i < h4) {
                float4 v = __ldg(px + i);
                vreg[k] = v;
                local_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, local_sq))));
            }
        }
        float wsum = wave32_sum(local_sq);
        if (lane == 0u) warp_sums[wid] = wsum;
        __syncthreads();
        float total_sq = wave32_sum((lane < n_warps) ? warp_sums[lane] : 0.0f);
        float s = rsqrtf(total_sq / static_cast<float>(hidden) + eps);
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            uint32_t i = tid + k * 256u;
            if (i < h4) {
                float4 w4 = __ldg(pw + i);
                float4 v = vreg[k];
                po[i] = make_float4(v.x * s * w4.x, v.y * s * w4.y, v.z * s * w4.z, v.w * s * w4.w);
            }
        }
        return;
    }

    float local_sq = 0.0f;
    for (uint32_t i = tid; i < hidden; i += blockDim.x) {
        float v = x_row[i];
        local_sq = fmaf(v, v, local_sq);
    }

    float wsum = wave32_sum(local_sq);
    if (lane == 0u) warp_sums[wid] = wsum;
    __syncthreads();

    float total_sq = wave32_sum((lane < n_warps) ? warp_sums[lane] : 0.0f);
    float s = rsqrtf(total_sq / static_cast<float>(hidden) + eps);
    for (uint32_t i = tid; i < hidden; i += blockDim.x) {
        o_row[i] = x_row[i] * s * weight[i];
    }
}

// ---------------------------------------------------------------------------
// 2. Single-Row Decode GEMVs (FP8 E4M3FN, Native BF16, NVFP4, MXFP8)
// ---------------------------------------------------------------------------
// Blackwell (sm_120+) 256-bit streaming global load with L1+L2 evict_first & 256B L2 hint.
// Compiles to `LDG.E.EF.EFL2.LTC256B.256` on sm_120a/sm_121a.
// Requires 32-byte aligned `ptr`!
#ifndef SMALLTIDE_ST_LD_EFL2_256_DEFINED
#define SMALLTIDE_ST_LD_EFL2_256_DEFINED
__device__ __forceinline__ void st_ld_efl2_256(const void* ptr, uint4& lo, uint4& hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && \
    (!defined(__CUDACC_VER_MAJOR__) || __CUDACC_VER_MAJOR__ > 12 || \
     (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9))
    asm("ld.global.L1::evict_first.L2::evict_first.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
          "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
        : "l"(ptr));
#else
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w)
        : "l"(ptr));
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
        : "l"(static_cast<const uint8_t*>(ptr) + 16));
#endif
}
#endif

template <bool L2_STREAM>
__device__ __forceinline__ void gemv_fp8_e4m3_f32_body(
    float* __restrict__ y,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scale,
    uint32_t n_rows,
    uint32_t k_cols
) {
    auto ld_w = [](const uint4* p) -> uint4 {
        if constexpr (L2_STREAM) { return st_ld_l2_evict_u4(p); } else { return __ldg(p); }
    };
    uint32_t warp_in_block = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp_in_block;
    if (row >= n_rows) return;

    const uint4* w_vec = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(row) * k_cols);
    const float4* x_vec = reinterpret_cast<const float4*>(x);
    uint32_t k_chunks16 = k_cols >> 4;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    auto dot16 = [&](uint4 w16, uint32_t c) {
        uint32_t base4 = c << 2;
        float4 x0 = st_ld_pdl_f4(x_vec + base4 + 0), x1 = st_ld_pdl_f4(x_vec + base4 + 1), x2 = st_ld_pdl_f4(x_vec + base4 + 2), x3 = st_ld_pdl_f4(x_vec + base4 + 3);
        float4 d0 = decode_fp8x4(w16.x), d1 = decode_fp8x4(w16.y), d2 = decode_fp8x4(w16.z), d3 = decode_fp8x4(w16.w);
        a0 = fmaf(d0.x, x0.x, a0); a0 = fmaf(d0.y, x0.y, a0); a0 = fmaf(d0.z, x0.z, a0); a0 = fmaf(d0.w, x0.w, a0);
        a1 = fmaf(d1.x, x1.x, a1); a1 = fmaf(d1.y, x1.y, a1); a1 = fmaf(d1.z, x1.z, a1); a1 = fmaf(d1.w, x1.w, a1);
        a2 = fmaf(d2.x, x2.x, a2); a2 = fmaf(d2.y, x2.y, a2); a2 = fmaf(d2.z, x2.z, a2); a2 = fmaf(d2.w, x2.w, a2);
        a3 = fmaf(d3.x, x3.x, a3); a3 = fmaf(d3.y, x3.y, a3); a3 = fmaf(d3.z, x3.z, a3); a3 = fmaf(d3.w, x3.w, a3);
    };
    if constexpr (L2_STREAM) {
        if (((k_cols & 31u) == 0u) && ((reinterpret_cast<uintptr_t>(w_fp8) & 31u) == 0u)) {
            const uint8_t* w_row = w_fp8 + static_cast<size_t>(row) * k_cols;
            const uint32_t k32 = k_cols >> 5;
            uint32_t c32 = lane;
            if (c32 + 32u < k32) {
                uint4 w0a, w0b, w1a, w1b;
                st_ld_nc_efl2_256b_256(w_row + (c32 << 5), w0a, w0b);
                st_ld_nc_efl2_256b_256(w_row + ((c32 + 32u) << 5), w1a, w1b);
                st_pdl_wait();
                dot16(w0a, c32 << 1);
                dot16(w0b, (c32 << 1) + 1u);
                dot16(w1a, (c32 + 32u) << 1);
                dot16(w1b, ((c32 + 32u) << 1) + 1u);
                c32 += 64u;
                for (; c32 + 32u < k32; c32 += 64u) {
                    uint4 nw0a, nw0b, nw1a, nw1b;
                    st_ld_nc_efl2_256b_256(w_row + (c32 << 5), nw0a, nw0b);
                    st_ld_nc_efl2_256b_256(w_row + ((c32 + 32u) << 5), nw1a, nw1b);
                    dot16(nw0a, c32 << 1);
                    dot16(nw0b, (c32 << 1) + 1u);
                    dot16(nw1a, (c32 + 32u) << 1);
                    dot16(nw1b, ((c32 + 32u) << 1) + 1u);
                }
            } else {
                uint4 w0a, w0b;
                bool has0 = (c32 < k32);
                if (has0) st_ld_nc_efl2_256b_256(w_row + (c32 << 5), w0a, w0b);
                st_pdl_wait();
                if (has0) {
                    dot16(w0a, c32 << 1);
                    dot16(w0b, (c32 << 1) + 1u);
                    c32 += 32u;
                }
            }
            for (; c32 < k32; c32 += 32u) {
                uint4 nw0a, nw0b;
                st_ld_nc_efl2_256b_256(w_row + (c32 << 5), nw0a, nw0b);
                dot16(nw0a, c32 << 1);
                dot16(nw0b, (c32 << 1) + 1u);
            }
            float sum = wave32_sum((a0 + a1) + (a2 + a3));
            if (lane == 0u) {
                float sc = (row_scale != nullptr) ? row_scale[row] : 1.0f;
                y[row] = sum * sc;
            }
            return;
        }
    }
    uint32_t c = lane;
    // Prefetch first 4x16B static weight chunks BEFORE `st_pdl_wait()` to overlap DRAM latency with upstream!
    if (c + 96u < k_chunks16) {
        uint4 w0 = ld_w(w_vec + c);
        uint4 w1 = ld_w(w_vec + c + 32u);
        uint4 w2 = ld_w(w_vec + c + 64u);
        uint4 w3 = ld_w(w_vec + c + 96u);
        st_pdl_wait();
        dot16(w0, c);
        dot16(w1, c + 32u);
        dot16(w2, c + 64u);
        dot16(w3, c + 96u);
        c += 128u;
        for (; c + 96u < k_chunks16; c += 128u) {
            uint4 nw0 = ld_w(w_vec + c);
            uint4 nw1 = ld_w(w_vec + c + 32u);
            uint4 nw2 = ld_w(w_vec + c + 64u);
            uint4 nw3 = ld_w(w_vec + c + 96u);
            dot16(nw0, c);
            dot16(nw1, c + 32u);
            dot16(nw2, c + 64u);
            dot16(nw3, c + 96u);
        }
    } else {
        st_pdl_wait();
    }
    for (; c < k_chunks16; c += 32u) dot16(ld_w(w_vec + c), c);
    float sum = wave32_sum((a0 + a1) + (a2 + a3));
    if (lane == 0u) {
        float sc = (row_scale != nullptr) ? row_scale[row] : 1.0f;
        y[row] = sum * sc;
    }
}

extern "C" __global__ void smalltide_gemv_fp8_e4m3_f32(
    float* __restrict__ y,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scale,
    uint32_t n_rows,
    uint32_t k_cols
) {
    gemv_fp8_e4m3_f32_body<false>(y, x, w_fp8, row_scale, n_rows, k_cols);
}

extern "C" __global__ void smalltide_gemv_fp8_e4m3_f32_l2s(
    float* __restrict__ y,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scale,
    uint32_t n_rows,
    uint32_t k_cols
) {
    gemv_fp8_e4m3_f32_body<true>(y, x, w_fp8, row_scale, n_rows, k_cols);
}

extern "C" __global__ void smalltide_gemv_bf16_f32(
    float* __restrict__ y,
    const float* __restrict__ x,
    const uint16_t* __restrict__ w_bf16,
    uint32_t n_rows,
    uint32_t k_cols
) {
    uint32_t warp_in_block = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp_in_block;
    if (row >= n_rows) return;

    const uint4* w_vec = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(row) * k_cols);
    const float4* x_vec = reinterpret_cast<const float4*>(x);
    uint32_t k_chunks8 = k_cols >> 3;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    auto dot8 = [&](uint4 w8, uint32_t c) {
        uint32_t base4 = c << 1;
        float4 x0 = x_vec[base4 + 0], x1 = x_vec[base4 + 1];
        float4 d0 = decode_bf16x4(make_uint2(w8.x, w8.y));
        float4 d1 = decode_bf16x4(make_uint2(w8.z, w8.w));
        a0 = fmaf(d0.x, x0.x, a0); a1 = fmaf(d0.y, x0.y, a1);
        a2 = fmaf(d0.z, x0.z, a2); a3 = fmaf(d0.w, x0.w, a3);
        a0 = fmaf(d1.x, x1.x, a0); a1 = fmaf(d1.y, x1.y, a1);
        a2 = fmaf(d1.z, x1.z, a2); a3 = fmaf(d1.w, x1.w, a3);
    };
    uint32_t c = lane;
    for (; c + 32u < k_chunks8; c += 64u) {
        uint4 wa = w_vec[c];
        uint4 wb = w_vec[c + 32u];
        dot8(wa, c);
        dot8(wb, c + 32u);
    }
    if (c < k_chunks8) dot8(w_vec[c], c);
    float sum = wave32_sum((a0 + a1) + (a2 + a3));
    if (lane == 0u) y[row] = sum;
}

extern "C" __global__ void smalltide_gemv_nvfp4_f32(
    float* __restrict__ y,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scales,
    float outer_scale,
    uint32_t n_rows,
    uint32_t k_cols
) {
    uint32_t warp_in_block = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp_in_block;
    if (row >= n_rows) return;

    uint32_t n_blocks16 = k_cols >> 4;
    const uint2* w_row = reinterpret_cast<const uint2*>(w_packed + static_cast<size_t>(row) * (k_cols >> 1));
    const uint8_t* s_row = w_scales + static_cast<size_t>(row) * n_blocks16;
    const float4* x_vec = reinterpret_cast<const float4*>(x);

    float acc = 0.0f;
    for (uint32_t b = lane; b < n_blocks16; b += 32u) {
        uint2 w8 = w_row[b];
        float blk_scale = decode_fp8_e4m3fn(s_row[b]);
        uint32_t base4 = b << 2;
        float4 x0 = x_vec[base4 + 0], x1 = x_vec[base4 + 1], x2 = x_vec[base4 + 2], x3 = x_vec[base4 + 3];
        float4 ev0, od0, ev1, od1;
        e2m1x8(w8.x, ev0, od0);
        e2m1x8(w8.y, ev1, od1);
        float sub = ev0.x * x0.x;
        sub = fmaf(od0.x, x0.y, sub); sub = fmaf(ev0.y, x0.z, sub); sub = fmaf(od0.y, x0.w, sub);
        sub = fmaf(ev0.z, x1.x, sub); sub = fmaf(od0.z, x1.y, sub); sub = fmaf(ev0.w, x1.z, sub); sub = fmaf(od0.w, x1.w, sub);
        sub = fmaf(ev1.x, x2.x, sub); sub = fmaf(od1.x, x2.y, sub); sub = fmaf(ev1.y, x2.z, sub); sub = fmaf(od1.y, x2.w, sub);
        sub = fmaf(ev1.z, x3.x, sub); sub = fmaf(od1.z, x3.y, sub); sub = fmaf(ev1.w, x3.z, sub); sub = fmaf(od1.w, x3.w, sub);
        acc = fmaf(sub, blk_scale, acc);
    }
    float sum = wave32_sum(acc);
    if (lane == 0u) y[row] = sum * outer_scale;
}

extern "C" __global__ void smalltide_gemv_mxfp8_f32(
    float* __restrict__ y,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t k_cols
) {
    uint32_t warp_in_block = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp_in_block;
    if (row >= n_rows) return;

    uint32_t n_blocks32 = k_cols >> 5;
    const uint4* w_vec = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(row) * k_cols);
    const uint8_t* s_row = w_scales + static_cast<size_t>(row) * n_blocks32;
    const float4* x_vec = reinterpret_cast<const float4*>(x);

    float acc = 0.0f;
    for (uint32_t b = lane; b < n_blocks32; b += 32u) {
        float blk_scale = decode_ue8m0(s_row[b]);
        uint4 wa = w_vec[b * 2u + 0u];
        uint4 wb = w_vec[b * 2u + 1u];
        uint32_t base4 = b << 3;
        float4 d0 = decode_fp8x4(wa.x), d1 = decode_fp8x4(wa.y), d2 = decode_fp8x4(wa.z), d3 = decode_fp8x4(wa.w);
        float4 d4 = decode_fp8x4(wb.x), d5 = decode_fp8x4(wb.y), d6 = decode_fp8x4(wb.z), d7 = decode_fp8x4(wb.w);
        float4 x0 = x_vec[base4 + 0], x1 = x_vec[base4 + 1], x2 = x_vec[base4 + 2], x3 = x_vec[base4 + 3];
        float4 x4 = x_vec[base4 + 4], x5 = x_vec[base4 + 5], x6 = x_vec[base4 + 6], x7 = x_vec[base4 + 7];
        float sub = 0.0f;
        sub = fmaf(d0.x, x0.x, sub); sub = fmaf(d0.y, x0.y, sub); sub = fmaf(d0.z, x0.z, sub); sub = fmaf(d0.w, x0.w, sub);
        sub = fmaf(d1.x, x1.x, sub); sub = fmaf(d1.y, x1.y, sub); sub = fmaf(d1.z, x1.z, sub); sub = fmaf(d1.w, x1.w, sub);
        sub = fmaf(d2.x, x2.x, sub); sub = fmaf(d2.y, x2.y, sub); sub = fmaf(d2.z, x2.z, sub); sub = fmaf(d2.w, x2.w, sub);
        sub = fmaf(d3.x, x3.x, sub); sub = fmaf(d3.y, x3.y, sub); sub = fmaf(d3.z, x3.z, sub); sub = fmaf(d3.w, x3.w, sub);
        sub = fmaf(d4.x, x4.x, sub); sub = fmaf(d4.y, x4.y, sub); sub = fmaf(d4.z, x4.z, sub); sub = fmaf(d4.w, x4.w, sub);
        sub = fmaf(d5.x, x5.x, sub); sub = fmaf(d5.y, x5.y, sub); sub = fmaf(d5.z, x5.z, sub); sub = fmaf(d5.w, x5.w, sub);
        sub = fmaf(d6.x, x6.x, sub); sub = fmaf(d6.y, x6.y, sub); sub = fmaf(d6.z, x6.z, sub); sub = fmaf(d6.w, x6.w, sub);
        sub = fmaf(d7.x, x7.x, sub); sub = fmaf(d7.y, x7.y, sub); sub = fmaf(d7.z, x7.z, sub); sub = fmaf(d7.w, x7.w, sub);
        acc = fmaf(sub, blk_scale, acc);
    }
    float sum = wave32_sum(acc);
    if (lane == 0u) y[row] = sum;
}


#include "moe_ops.cuh"
#include "native_moe_ops.cuh"
#include "attn_ops.cuh"
#include "inkling2_ops.cuh"
#include "batched_ops.cuh"
#include "prefill_ops.cuh"
#include "attn_staged_ops.cuh"
#include "gemm_staged_ops.cuh"
#include "gemm_tma_ops.cuh"
#include "drafter_ops.cuh"
#include "vision_ops.cuh"
#include "exl3_ops.cuh"
#include "glm5_ops.cuh"
#include "qwen4_ops.cuh"
#include "nemochonk_ops.cuh"
#include "tsuki_ops.cuh"

// ---------------------------------------------------------------------------
// 3. Multi-Segment GEMV & Tensor Core Multi-Segment GEMM
// ---------------------------------------------------------------------------
struct GemvSeg {
    const uint8_t* w;
    const float* scale;
    const float* x;
    float* y;
    uint32_t n_rows;
    uint32_t k_cols;
    uint32_t is_f32;
    uint32_t row_start;
};
struct GemvMultiArgs {
    GemvSeg seg[8];
    uint32_t n_seg;
    uint32_t total_rows;
};

extern "C" __global__ void smalltide_gemv_multi(GemvMultiArgs a) {
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    uint32_t grow = blockIdx.x * 4u + warp;
    if (grow >= a.total_rows) return;
    uint32_t si = 0u;
    #pragma unroll
    for (uint32_t i = 1u; i < 8u; ++i) {
        if (i < a.n_seg && grow >= a.seg[i].row_start) si = i;
    }
    const GemvSeg sg = a.seg[si];
    uint32_t row = grow - sg.row_start;
    const float4* xv = reinterpret_cast<const float4*>(sg.x);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (sg.is_f32 == 1u) {
        const float4* wv = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(sg.w) + static_cast<size_t>(row) * sg.k_cols);
        for (uint32_t i = lane; i < (sg.k_cols >> 2); i += 32u) {
            float4 w4 = wv[i], x4 = xv[i];
            a0 = fmaf(w4.x, x4.x, a0); a1 = fmaf(w4.y, x4.y, a1); a2 = fmaf(w4.z, x4.z, a2); a3 = fmaf(w4.w, x4.w, a3);
        }
        float s = wave32_sum((a0 + a1) + (a2 + a3));
        if (lane == 0u) sg.y[row] = s;
        return;
    }
    if (sg.is_f32 == 2u) {
        const uint4* w_vec = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(sg.w) + static_cast<size_t>(row) * sg.k_cols);
        uint32_t k8 = sg.k_cols >> 3;
        auto dot8 = [&](uint4 w8, uint32_t c) {
            uint32_t b4 = c << 1;
            float4 x0 = xv[b4 + 0], x1 = xv[b4 + 1];
            float4 d0 = decode_bf16x4(make_uint2(w8.x, w8.y));
            float4 d1 = decode_bf16x4(make_uint2(w8.z, w8.w));
            a0 = fmaf(d0.x, x0.x, a0); a1 = fmaf(d0.y, x0.y, a1); a2 = fmaf(d0.z, x0.z, a2); a3 = fmaf(d0.w, x0.w, a3);
            a0 = fmaf(d1.x, x1.x, a0); a1 = fmaf(d1.y, x1.y, a1); a2 = fmaf(d1.z, x1.z, a2); a3 = fmaf(d1.w, x1.w, a3);
        };
        uint32_t c = lane;
        for (; c + 32u < k8; c += 64u) { uint4 wa = w_vec[c], wb = w_vec[c + 32u]; dot8(wa, c); dot8(wb, c + 32u); }
        if (c < k8) dot8(w_vec[c], c);
        float s = wave32_sum((a0 + a1) + (a2 + a3));
        if (lane == 0u) sg.y[row] = s;
        return;
    }
    const uint4* w_vec = reinterpret_cast<const uint4*>(sg.w + static_cast<size_t>(row) * sg.k_cols);
    uint32_t k16 = sg.k_cols >> 4;
    auto dot16 = [&](uint4 w16, uint32_t c) {
        uint32_t b4 = c << 2;
        float4 x0 = __ldg(xv + b4 + 0), x1 = __ldg(xv + b4 + 1), x2 = __ldg(xv + b4 + 2), x3 = __ldg(xv + b4 + 3);
        float4 d0 = decode_fp8x4(w16.x), d1 = decode_fp8x4(w16.y), d2 = decode_fp8x4(w16.z), d3 = decode_fp8x4(w16.w);
        a0 = fmaf(d0.x, x0.x, a0); a0 = fmaf(d0.y, x0.y, a0); a0 = fmaf(d0.z, x0.z, a0); a0 = fmaf(d0.w, x0.w, a0);
        a1 = fmaf(d1.x, x1.x, a1); a1 = fmaf(d1.y, x1.y, a1); a1 = fmaf(d1.z, x1.z, a1); a1 = fmaf(d1.w, x1.w, a1);
        a2 = fmaf(d2.x, x2.x, a2); a2 = fmaf(d2.y, x2.y, a2); a2 = fmaf(d2.z, x2.z, a2); a2 = fmaf(d2.w, x2.w, a2);
        a3 = fmaf(d3.x, x3.x, a3); a3 = fmaf(d3.y, x3.y, a3); a3 = fmaf(d3.z, x3.z, a3); a3 = fmaf(d3.w, x3.w, a3);
    };
    uint32_t c = lane;
    for (; c + 96u < k16; c += 128u) {
        uint4 w0 = __ldg(w_vec + c), w1 = __ldg(w_vec + c + 32u), w2 = __ldg(w_vec + c + 64u), w3 = __ldg(w_vec + c + 96u);
        dot16(w0, c); dot16(w1, c + 32u); dot16(w2, c + 64u); dot16(w3, c + 96u);
    }
    for (; c < k16; c += 32u) dot16(__ldg(w_vec + c), c);
    float s = wave32_sum((a0 + a1) + (a2 + a3));
    if (lane == 0u) sg.y[row] = s * sg.scale[row];
}

// Blackwell 256-bit EFL2 single-row multi-segment GEMV (prefetch chunk 0/1 before st_pdl_wait()).
extern "C" __global__ __launch_bounds__(128, 4) void smalltide_gemv_multi_efl2(GemvMultiArgs a) {
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    uint32_t grow = blockIdx.x * 4u + warp;
    if (grow >= a.total_rows) return;
    uint32_t si = 0u;
    #pragma unroll
    for (uint32_t i = 1u; i < 8u; ++i) {
        if (i < a.n_seg && grow >= a.seg[i].row_start) si = i;
    }
    const GemvSeg sg = a.seg[si];
    uint32_t row = grow - sg.row_start;
    const float4* xv = reinterpret_cast<const float4*>(sg.x);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (sg.is_f32 == 1u) {
        st_pdl_wait();
        const float4* wv = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(sg.w) + static_cast<size_t>(row) * sg.k_cols);
        for (uint32_t i = lane; i < (sg.k_cols >> 2); i += 32u) {
            float4 w4 = wv[i], x4 = xv[i];
            a0 = fmaf(w4.x, x4.x, a0); a1 = fmaf(w4.y, x4.y, a1); a2 = fmaf(w4.z, x4.z, a2); a3 = fmaf(w4.w, x4.w, a3);
        }
        float s = wave32_sum((a0 + a1) + (a2 + a3));
        if (lane == 0u) sg.y[row] = s;
        return;
    }
    if (sg.is_f32 == 2u) {
        st_pdl_wait();
        const uint4* w_vec = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(sg.w) + static_cast<size_t>(row) * sg.k_cols);
        uint32_t k8 = sg.k_cols >> 3;
        auto dot8 = [&](uint4 w8, uint32_t c) {
            uint32_t b4 = c << 1;
            float4 x0 = xv[b4 + 0], x1 = xv[b4 + 1];
            float4 d0 = decode_bf16x4(make_uint2(w8.x, w8.y));
            float4 d1 = decode_bf16x4(make_uint2(w8.z, w8.w));
            a0 = fmaf(d0.x, x0.x, a0); a1 = fmaf(d0.y, x0.y, a1); a2 = fmaf(d0.z, x0.z, a2); a3 = fmaf(d0.w, x0.w, a3);
            a0 = fmaf(d1.x, x1.x, a0); a1 = fmaf(d1.y, x1.y, a1); a2 = fmaf(d1.z, x1.z, a2); a3 = fmaf(d1.w, x1.w, a3);
        };
        uint32_t c = lane;
        for (; c + 32u < k8; c += 64u) { uint4 wa = w_vec[c], wb = w_vec[c + 32u]; dot8(wa, c); dot8(wb, c + 32u); }
        if (c < k8) dot8(w_vec[c], c);
        float s = wave32_sum((a0 + a1) + (a2 + a3));
        if (lane == 0u) sg.y[row] = s;
        return;
    }
    const uint8_t* w_row = sg.w + static_cast<size_t>(row) * sg.k_cols;
    auto dot16 = [&](uint4 w16, uint32_t c) {
        uint32_t b4 = c << 2;
        float4 x0 = st_ld_pdl_f4(xv + b4 + 0), x1 = st_ld_pdl_f4(xv + b4 + 1), x2 = st_ld_pdl_f4(xv + b4 + 2), x3 = st_ld_pdl_f4(xv + b4 + 3);
        float4 d0 = decode_fp8x4(w16.x), d1 = decode_fp8x4(w16.y), d2 = decode_fp8x4(w16.z), d3 = decode_fp8x4(w16.w);
        a0 = fmaf(d0.x, x0.x, a0); a0 = fmaf(d0.y, x0.y, a0); a0 = fmaf(d0.z, x0.z, a0); a0 = fmaf(d0.w, x0.w, a0);
        a1 = fmaf(d1.x, x1.x, a1); a1 = fmaf(d1.y, x1.y, a1); a1 = fmaf(d1.z, x1.z, a1); a1 = fmaf(d1.w, x1.w, a1);
        a2 = fmaf(d2.x, x2.x, a2); a2 = fmaf(d2.y, x2.y, a2); a2 = fmaf(d2.z, x2.z, a2); a2 = fmaf(d2.w, x2.w, a2);
        a3 = fmaf(d3.x, x3.x, a3); a3 = fmaf(d3.y, x3.y, a3); a3 = fmaf(d3.z, x3.z, a3); a3 = fmaf(d3.w, x3.w, a3);
    };
    if (((sg.k_cols & 31u) == 0u) && ((reinterpret_cast<uintptr_t>(sg.w) & 31u) == 0u)) {
        uint32_t k32 = sg.k_cols >> 5;
        uint32_t c32 = lane;
        if (c32 + 32u < k32) {
            uint4 w0a, w0b, w1a, w1b;
            st_ld_nc_efl2_256b_256(w_row + (c32 << 5), w0a, w0b);
            st_ld_nc_efl2_256b_256(w_row + ((c32 + 32u) << 5), w1a, w1b);
            st_pdl_wait();
            dot16(w0a, c32 << 1); dot16(w0b, (c32 << 1) + 1u);
            dot16(w1a, (c32 + 32u) << 1); dot16(w1b, ((c32 + 32u) << 1) + 1u);
            c32 += 64u;
            for (; c32 + 32u < k32; c32 += 64u) {
                uint4 nw0a, nw0b, nw1a, nw1b;
                st_ld_nc_efl2_256b_256(w_row + (c32 << 5), nw0a, nw0b);
                st_ld_nc_efl2_256b_256(w_row + ((c32 + 32u) << 5), nw1a, nw1b);
                dot16(nw0a, c32 << 1); dot16(nw0b, (c32 << 1) + 1u);
                dot16(nw1a, (c32 + 32u) << 1); dot16(nw1b, ((c32 + 32u) << 1) + 1u);
            }
        } else {
            uint4 w0a, w0b;
            bool has0 = (c32 < k32);
            if (has0) st_ld_nc_efl2_256b_256(w_row + (c32 << 5), w0a, w0b);
            st_pdl_wait();
            if (has0) {
                dot16(w0a, c32 << 1); dot16(w0b, (c32 << 1) + 1u);
                c32 += 32u;
            }
        }
        for (; c32 < k32; c32 += 32u) {
            uint4 nw0a, nw0b;
            st_ld_nc_efl2_256b_256(w_row + (c32 << 5), nw0a, nw0b);
            dot16(nw0a, c32 << 1); dot16(nw0b, (c32 << 1) + 1u);
        }
        float s = wave32_sum((a0 + a1) + (a2 + a3));
        if (lane == 0u) sg.y[row] = s * sg.scale[row];
        return;
    }
    const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);
    uint32_t k16 = sg.k_cols >> 4;
    uint32_t c = lane;
    if (c + 96u < k16) {
        uint4 w0 = st_ld_l2_evict_u4(w_vec + c);
        uint4 w1 = st_ld_l2_evict_u4(w_vec + c + 32u);
        uint4 w2 = st_ld_l2_evict_u4(w_vec + c + 64u);
        uint4 w3 = st_ld_l2_evict_u4(w_vec + c + 96u);
        st_pdl_wait();
        dot16(w0, c); dot16(w1, c + 32u); dot16(w2, c + 64u); dot16(w3, c + 96u);
        c += 128u;
        for (; c + 96u < k16; c += 128u) {
            uint4 nw0 = st_ld_l2_evict_u4(w_vec + c);
            uint4 nw1 = st_ld_l2_evict_u4(w_vec + c + 32u);
            uint4 nw2 = st_ld_l2_evict_u4(w_vec + c + 64u);
            uint4 nw3 = st_ld_l2_evict_u4(w_vec + c + 96u);
            dot16(nw0, c); dot16(nw1, c + 32u); dot16(nw2, c + 64u); dot16(nw3, c + 96u);
        }
    } else {
        st_pdl_wait();
    }
    for (; c < k16; c += 32u) dot16(st_ld_l2_evict_u4(w_vec + c), c);
    float s = wave32_sum((a0 + a1) + (a2 + a3));
    if (lane == 0u) sg.y[row] = s * sg.scale[row];
}

extern "C" __global__ void smalltide_gemv_multi_rows(GemvMultiArgs a, uint32_t m_rows) {
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    uint32_t grow = blockIdx.x * 4u + warp;
    if (grow >= a.total_rows) return;
    uint32_t si = 0u;
    #pragma unroll
    for (uint32_t i = 1u; i < 8u; ++i) {
        if (i < a.n_seg && grow >= a.seg[i].row_start) si = i;
    }
    const GemvSeg sg = a.seg[si];
    uint32_t row = grow - sg.row_start;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (sg.is_f32 == 1u) {
        const float4* wv = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(sg.w) + static_cast<size_t>(row) * sg.k_cols);
        // A row's weight chunks 18 at a time before they are used (same sums and order): one at
        // a time is a memory round trip per 128 inputs.
        const uint32_t nq = sg.k_cols >> 2;
        for (uint32_t i0 = lane; i0 < nq; i0 += 18u * 32u) {
            float4 w18[18];
            #pragma unroll
            for (uint32_t j = 0u; j < 18u; ++j) w18[j] = (i0 + 32u * j < nq) ? wv[i0 + 32u * j] : make_float4(0, 0, 0, 0);
            #pragma unroll
            for (uint32_t j = 0u; j < 18u; ++j) {
                uint32_t i = i0 + 32u * j;
                if (i < nq) {
                    float4 w4 = w18[j];
                    #pragma unroll
                    for (uint32_t t = 0u; t < 8u; ++t) {
                        if (t < m_rows) {
                            float4 x4 = reinterpret_cast<const float4*>(sg.x + static_cast<size_t>(t) * sg.k_cols)[i];
                            acc[t] = fmaf(w4.x, x4.x, fmaf(w4.y, x4.y, fmaf(w4.z, x4.z, fmaf(w4.w, x4.w, acc[t]))));
                        }
                    }
                }
            }
        }
        #pragma unroll
        for (uint32_t t = 0u; t < 8u; ++t) {
            if (t < m_rows) {
                float s = wave32_sum(acc[t]);
                if (lane == 0u) sg.y[static_cast<size_t>(t) * sg.n_rows + row] = s;
            }
        }
        return;
    }
    if (sg.is_f32 == 2u) {
        const uint4* w_vec = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(sg.w) + static_cast<size_t>(row) * sg.k_cols);
        uint32_t k8 = sg.k_cols >> 3;
        auto dot8 = [&](uint4 w8, uint32_t c) {
            float4 d0 = decode_bf16x4(make_uint2(w8.x, w8.y));
            float4 d1 = decode_bf16x4(make_uint2(w8.z, w8.w));
            #pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) {
                if (t < m_rows) {
                    const float4* xv = reinterpret_cast<const float4*>(sg.x + static_cast<size_t>(t) * sg.k_cols) + (c << 1);
                    float4 x0 = xv[0], x1 = xv[1];
                    float s = acc[t];
                    s = fmaf(d0.x, x0.x, s); s = fmaf(d0.y, x0.y, s); s = fmaf(d0.z, x0.z, s); s = fmaf(d0.w, x0.w, s);
                    s = fmaf(d1.x, x1.x, s); s = fmaf(d1.y, x1.y, s); s = fmaf(d1.z, x1.z, s); s = fmaf(d1.w, x1.w, s);
                    acc[t] = s;
                }
            }
        };
        uint32_t c = lane;
        for (; c + 32u < k8; c += 64u) { uint4 wa = w_vec[c], wb = w_vec[c + 32u]; dot8(wa, c); dot8(wb, c + 32u); }
        if (c < k8) dot8(w_vec[c], c);
        #pragma unroll
        for (uint32_t t = 0u; t < 8u; ++t) {
            if (t < m_rows) {
                float s = wave32_sum(acc[t]);
                if (lane == 0u) sg.y[static_cast<size_t>(t) * sg.n_rows + row] = s;
            }
        }
        return;
    }
    const uint4* w_vec = reinterpret_cast<const uint4*>(sg.w + static_cast<size_t>(row) * sg.k_cols);
    uint32_t k16 = sg.k_cols >> 4;
    auto dot16 = [&](uint4 w16, uint32_t c) {
        float4 d0 = decode_fp8x4(w16.x), d1 = decode_fp8x4(w16.y), d2 = decode_fp8x4(w16.z), d3 = decode_fp8x4(w16.w);
        #pragma unroll
        for (uint32_t t = 0u; t < 8u; ++t) {
            if (t < m_rows) {
                const float4* xv = reinterpret_cast<const float4*>(sg.x + static_cast<size_t>(t) * sg.k_cols) + (c << 2);
                float4 x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];
                float s = acc[t];
                s = fmaf(d0.x, x0.x, s); s = fmaf(d0.y, x0.y, s); s = fmaf(d0.z, x0.z, s); s = fmaf(d0.w, x0.w, s);
                s = fmaf(d1.x, x1.x, s); s = fmaf(d1.y, x1.y, s); s = fmaf(d1.z, x1.z, s); s = fmaf(d1.w, x1.w, s);
                s = fmaf(d2.x, x2.x, s); s = fmaf(d2.y, x2.y, s); s = fmaf(d2.z, x2.z, s); s = fmaf(d2.w, x2.w, s);
                s = fmaf(d3.x, x3.x, s); s = fmaf(d3.y, x3.y, s); s = fmaf(d3.z, x3.z, s); s = fmaf(d3.w, x3.w, s);
                acc[t] = s;
            }
        }
    };
    uint32_t c = lane;
    for (; c + 32u < k16; c += 64u) { uint4 wa = w_vec[c], wb = w_vec[c + 32u]; dot16(wa, c); dot16(wb, c + 32u); }
    if (c < k16) dot16(w_vec[c], c);
    float sc = sg.scale[row];
    #pragma unroll
    for (uint32_t t = 0u; t < 8u; ++t) {
        if (t < m_rows) {
            float s = wave32_sum(acc[t]);
            if (lane == 0u) sg.y[static_cast<size_t>(t) * sg.n_rows + row] = s * sc;
        }
    }
}

template <uint32_t RG>
__device__ __forceinline__ void gemv_multi_wmma_rg(GemvMultiArgs a, uint32_t m_rows) {
    uint32_t warp = threadIdx.x >> 5, l = threadIdx.x & 31u;
    uint32_t g = l >> 2, tid = l & 3u;
    uint32_t kw = (RG == 1u) ? (blockDim.x >> 5) : 1u;
    uint32_t n0 = (RG == 1u) ? (blockIdx.x * 16u) : ((blockIdx.x * (blockDim.x >> 5) + warp) * 16u);
    if (n0 >= a.total_rows) return;
    uint32_t si = 0u;
    #pragma unroll
    for (uint32_t i = 1u; i < 8u; ++i) {
        if (i < a.n_seg && n0 >= a.seg[i].row_start) si = i;
    }
    const GemvSeg sg = a.seg[si];
    uint32_t n_local = n0 - sg.row_start;
    uint32_t nl = n_local + g, nh = nl + 8u;
    bool blo = nl < sg.n_rows, bhi = nh < sg.n_rows;
    const uint8_t* wlo = sg.w + static_cast<size_t>(blo ? nl : 0u) * sg.k_cols;
    const uint8_t* whi = sg.w + static_cast<size_t>(bhi ? nh : 0u) * sg.k_cols;
    const float* xr0[RG]; const float* xr1[RG];
    bool ok0[RG], ok1[RG];
    MmaTile16x16 c[RG];
    #pragma unroll
    for (uint32_t rg = 0u; rg < RG; ++rg) {
        uint32_t ma = 16u * rg + g, mb = ma + 8u;
        ok0[rg] = ma < m_rows; ok1[rg] = mb < m_rows;
        xr0[rg] = sg.x + static_cast<size_t>(ok0[rg] ? ma : 0u) * sg.k_cols;
        xr1[rg] = sg.x + static_cast<size_t>(ok1[rg] ? mb : 0u) * sg.k_cols;
        c[rg] = mma_zero();
    }
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    if ((sg.k_cols & 63u) == 0u) {
        if constexpr (RG == 1u) {
            if (m_rows <= 8u) {
                uint32_t k_step = kw * 64u;
                uint32_t k0 = warp * 64u;
                if (k0 < sg.k_cols) {
                    uint32_t kb = k0 + tid * 16u;
                    uint4 wl = blo ? __ldg(reinterpret_cast<const uint4*>(wlo + kb)) : zero4;
                    uint4 wh = bhi ? __ldg(reinterpret_cast<const uint4*>(whi + kb)) : zero4;
                    for (uint32_t k = k0; k < sg.k_cols; k += k_step) {
                        uint32_t kn = k + k_step;
                        uint4 wl_n = zero4, wh_n = zero4;
                        if (kn < sg.k_cols) {
                            uint32_t kbn = kn + tid * 16u;
                            wl_n = blo ? __ldg(reinterpret_cast<const uint4*>(wlo + kbn)) : zero4;
                            wh_n = bhi ? __ldg(reinterpret_cast<const uint4*>(whi + kbn)) : zero4;
                        }
                        const float4* xp = reinterpret_cast<const float4*>(xr0[0] + k + tid * 16u);
                        float4 x0 = ok0[0] ? __ldg(xp + 0) : make_float4(0, 0, 0, 0);
                        float4 x1 = ok0[0] ? __ldg(xp + 1) : make_float4(0, 0, 0, 0);
                        float4 x2 = ok0[0] ? __ldg(xp + 2) : make_float4(0, 0, 0, 0);
                        float4 x3 = ok0[0] ? __ldg(xp + 3) : make_float4(0, 0, 0, 0);
                        st_mma_16x16x16_f16(c[0], pack_f16x2_rn(x0.x, x0.y), 0u, pack_f16x2_rn(x0.z, x0.w), 0u,
                            decode_fp8x2_half2_bits(static_cast<uint16_t>(wl.x & 0xFFFFu)),
                            decode_fp8x2_half2_bits(static_cast<uint16_t>(wl.x >> 16)),
                            decode_fp8x2_half2_bits(static_cast<uint16_t>(wh.x & 0xFFFFu)),
                            decode_fp8x2_half2_bits(static_cast<uint16_t>(wh.x >> 16)));
                        st_mma_16x16x16_f16(c[0], pack_f16x2_rn(x1.x, x1.y), 0u, pack_f16x2_rn(x1.z, x1.w), 0u,
                            decode_fp8x2_half2_bits(static_cast<uint16_t>(wl.y & 0xFFFFu)),
                            decode_fp8x2_half2_bits(static_cast<uint16_t>(wl.y >> 16)),
                            decode_fp8x2_half2_bits(static_cast<uint16_t>(wh.y & 0xFFFFu)),
                            decode_fp8x2_half2_bits(static_cast<uint16_t>(wh.y >> 16)));
                        st_mma_16x16x16_f16(c[0], pack_f16x2_rn(x2.x, x2.y), 0u, pack_f16x2_rn(x2.z, x2.w), 0u,
                            decode_fp8x2_half2_bits(static_cast<uint16_t>(wl.z & 0xFFFFu)),
                            decode_fp8x2_half2_bits(static_cast<uint16_t>(wl.z >> 16)),
                            decode_fp8x2_half2_bits(static_cast<uint16_t>(wh.z & 0xFFFFu)),
                            decode_fp8x2_half2_bits(static_cast<uint16_t>(wh.z >> 16)));
                        st_mma_16x16x16_f16(c[0], pack_f16x2_rn(x3.x, x3.y), 0u, pack_f16x2_rn(x3.z, x3.w), 0u,
                            decode_fp8x2_half2_bits(static_cast<uint16_t>(wl.w & 0xFFFFu)),
                            decode_fp8x2_half2_bits(static_cast<uint16_t>(wl.w >> 16)),
                            decode_fp8x2_half2_bits(static_cast<uint16_t>(wh.w & 0xFFFFu)),
                            decode_fp8x2_half2_bits(static_cast<uint16_t>(wh.w >> 16)));
                        wl = wl_n;
                        wh = wh_n;
                    }
                }
                if (kw > 1u) {
                    __shared__ float4 s_red[8][32];
                    if (warp > 0u) s_red[warp][l] = make_float4(c[0].v[0], c[0].v[1], c[0].v[4], c[0].v[5]);
                    __syncthreads();
                    if (warp == 0u) {
                        for (uint32_t w = 1u; w < kw; ++w) {
                            float4 r = s_red[w][l];
                            c[0].v[0] += r.x; c[0].v[1] += r.y; c[0].v[4] += r.z; c[0].v[5] += r.w;
                        }
                        store_mma_tile_scaled(sg.y, sg.scale, m_rows, sg.n_rows, 0u, n_local, g, tid, c[0]);
                    }
                } else {
                    store_mma_tile_scaled(sg.y, sg.scale, m_rows, sg.n_rows, 0u, n_local, g, tid, c[0]);
                }
                return;
            }
            if (kw > 1u) {
                uint32_t k_step = kw * 64u;
                for (uint32_t k = warp * 64u; k < sg.k_cols; k += k_step) {
                    uint32_t kb = k + tid * 16u;
                    uint4 wl = blo ? *reinterpret_cast<const uint4*>(wlo + kb) : zero4;
                    uint4 wh = bhi ? *reinterpret_cast<const uint4*>(whi + kb) : zero4;
                    const float4* xp0 = reinterpret_cast<const float4*>(xr0[0] + kb);
                    const float4* xp1 = reinterpret_cast<const float4*>(xr1[0] + kb);
                    uint32_t wlw[4] = {wl.x, wl.y, wl.z, wl.w};
                    uint32_t whw[4] = {wh.x, wh.y, wh.z, wh.w};
                    #pragma unroll
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        float4 xa = ok0[0] ? xp0[s] : make_float4(0, 0, 0, 0);
                        float4 xb = ok1[0] ? xp1[s] : make_float4(0, 0, 0, 0);
                        st_mma_16x16x16_f16(c[0],
                            pack_f16x2_rn(xa.x, xa.y), pack_f16x2_rn(xb.x, xb.y),
                            pack_f16x2_rn(xa.z, xa.w), pack_f16x2_rn(xb.z, xb.w),
                            decode_fp8x2_half2_bits(static_cast<uint16_t>(wlw[s] & 0xFFFFu)),
                            decode_fp8x2_half2_bits(static_cast<uint16_t>(wlw[s] >> 16)),
                            decode_fp8x2_half2_bits(static_cast<uint16_t>(whw[s] & 0xFFFFu)),
                            decode_fp8x2_half2_bits(static_cast<uint16_t>(whw[s] >> 16)));
                    }
                }
                __shared__ float4 s_red_lo[8][32];
                __shared__ float4 s_red_hi[8][32];
                if (warp > 0u) {
                    s_red_lo[warp][l] = make_float4(c[0].v[0], c[0].v[1], c[0].v[4], c[0].v[5]);
                    s_red_hi[warp][l] = make_float4(c[0].v[2], c[0].v[3], c[0].v[6], c[0].v[7]);
                }
                __syncthreads();
                if (warp == 0u) {
                    for (uint32_t w = 1u; w < kw; ++w) {
                        float4 r0 = s_red_lo[w][l];
                        float4 r1 = s_red_hi[w][l];
                        c[0].v[0] += r0.x; c[0].v[1] += r0.y; c[0].v[4] += r0.z; c[0].v[5] += r0.w;
                        c[0].v[2] += r1.x; c[0].v[3] += r1.y; c[0].v[6] += r1.z; c[0].v[7] += r1.w;
                    }
                    store_mma_tile_scaled(sg.y, sg.scale, m_rows, sg.n_rows, 0u, n_local, g, tid, c[0]);
                }
                return;
            }
        }
        for (uint32_t k = 0u; k < sg.k_cols; k += 64u) {
            uint32_t kb = k + tid * 16u;
            uint4 wl = blo ? *reinterpret_cast<const uint4*>(wlo + kb) : zero4;
            uint4 wh = bhi ? *reinterpret_cast<const uint4*>(whi + kb) : zero4;
            uint32_t wlw[4] = {wl.x, wl.y, wl.z, wl.w};
            uint32_t whw[4] = {wh.x, wh.y, wh.z, wh.w};
            uint32_t bl[8], bh[8];
            #pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                bl[2u * s + 0u] = decode_fp8x2_half2_bits(static_cast<uint16_t>(wlw[s] & 0xFFFFu));
                bl[2u * s + 1u] = decode_fp8x2_half2_bits(static_cast<uint16_t>(wlw[s] >> 16));
                bh[2u * s + 0u] = decode_fp8x2_half2_bits(static_cast<uint16_t>(whw[s] & 0xFFFFu));
                bh[2u * s + 1u] = decode_fp8x2_half2_bits(static_cast<uint16_t>(whw[s] >> 16));
            }
            #pragma unroll
            for (uint32_t rg = 0u; rg < RG; ++rg) {
                const float4* xp0 = reinterpret_cast<const float4*>(xr0[rg] + kb);
                const float4* xp1 = reinterpret_cast<const float4*>(xr1[rg] + kb);
                #pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    float4 xa = ok0[rg] ? xp0[s] : make_float4(0, 0, 0, 0);
                    float4 xb = ok1[rg] ? xp1[s] : make_float4(0, 0, 0, 0);
                    st_mma_16x16x16_f16(c[rg],
                        pack_f16x2_rn(xa.x, xa.y), pack_f16x2_rn(xb.x, xb.y),
                        pack_f16x2_rn(xa.z, xa.w), pack_f16x2_rn(xb.z, xb.w),
                        bl[2u * s + 0u], bl[2u * s + 1u], bh[2u * s + 0u], bh[2u * s + 1u]);
                }
            }
        }
    } else {
        for (uint32_t k = 0u; k < sg.k_cols; k += 16u) {
            uint32_t kb = k + tid * 4u;
            uint32_t wl = blo ? *reinterpret_cast<const uint32_t*>(wlo + kb) : 0u;
            uint32_t wh = bhi ? *reinterpret_cast<const uint32_t*>(whi + kb) : 0u;
            uint32_t b0l = decode_fp8x2_half2_bits(static_cast<uint16_t>(wl & 0xFFFFu));
            uint32_t b1l = decode_fp8x2_half2_bits(static_cast<uint16_t>(wl >> 16));
            uint32_t b0h = decode_fp8x2_half2_bits(static_cast<uint16_t>(wh & 0xFFFFu));
            uint32_t b1h = decode_fp8x2_half2_bits(static_cast<uint16_t>(wh >> 16));
            #pragma unroll
            for (uint32_t rg = 0u; rg < RG; ++rg) {
                float4 xa = ok0[rg] ? *reinterpret_cast<const float4*>(xr0[rg] + kb) : make_float4(0, 0, 0, 0);
                float4 xb = ok1[rg] ? *reinterpret_cast<const float4*>(xr1[rg] + kb) : make_float4(0, 0, 0, 0);
                uint32_t a0 = pack_f16x2_rn(xa.x, xa.y), a2 = pack_f16x2_rn(xa.z, xa.w);
                uint32_t a1 = pack_f16x2_rn(xb.x, xb.y), a3 = pack_f16x2_rn(xb.z, xb.w);
                st_mma_16x16x16_f16(c[rg], a0, a1, a2, a3, b0l, b1l, b0h, b1h);
            }
        }
    }
    #pragma unroll
    for (uint32_t rg = 0u; rg < RG; ++rg) {
        store_mma_tile_scaled(sg.y, sg.scale, m_rows, sg.n_rows, 16u * rg, n_local, g, tid, c[rg]);
    }
}

extern "C" __global__ void smalltide_gemv_multi_wmma(GemvMultiArgs a, uint32_t m_rows) { gemv_multi_wmma_rg<1u>(a, m_rows); }
extern "C" __global__ void smalltide_gemv_multi_wmma_m32(GemvMultiArgs a, uint32_t m_rows) { gemv_multi_wmma_rg<2u>(a, m_rows); }
extern "C" __global__ void smalltide_gemv_multi_wmma_m64(GemvMultiArgs a, uint32_t m_rows) { gemv_multi_wmma_rg<4u>(a, m_rows); }

// High-occupancy N=8 multi-segment FP8 WMMA kernel for small decode/verify batches (`m_rows <= 16`, `k_cols % 64 == 0`).
template <bool APPLY_RELU2, bool L2_STREAM = false>
__device__ __forceinline__ void gemv_multi_wmma_n8_body(GemvMultiArgs a, uint32_t m_rows, float clamp_scale) {
    auto ld_w = [](const uint4* p) -> uint4 {
        if constexpr (L2_STREAM) { return st_ld_l2_evict_u4(p); } else { return __ldg(p); }
    };
    uint32_t warp = threadIdx.x >> 5, l = threadIdx.x & 31u;
    uint32_t g = l >> 2, tid = l & 3u;
    uint32_t kw = blockDim.x >> 5;
    uint32_t n0 = blockIdx.x * 8u;
    if (n0 >= a.total_rows) return;
    uint32_t si = 0u;
    #pragma unroll
    for (uint32_t i = 1u; i < 8u; ++i) {
        if (i < a.n_seg && n0 >= a.seg[i].row_start) si = i;
    }
    const GemvSeg sg = a.seg[si];
    uint32_t n_local = n0 - sg.row_start;
    uint32_t nl = n_local + g;
    bool blo = nl < sg.n_rows;
    const uint8_t* wlo = reinterpret_cast<const uint8_t*>(sg.w) + static_cast<size_t>(blo ? nl : 0u) * sg.k_cols;
    bool oka = g < m_rows;
    bool okb = (g + 8u) < m_rows;
    const float* xr0 = sg.x + static_cast<size_t>(oka ? g : 0u) * sg.k_cols;
    const float* xr1 = sg.x + static_cast<size_t>(okb ? (g + 8u) : 0u) * sg.k_cols;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    uint32_t k_step = kw * 64u;
    uint32_t k0 = warp * 64u;
    if (k0 < sg.k_cols) {
        uint4 w0 = blo ? ld_w(reinterpret_cast<const uint4*>(wlo + k0 + tid * 16u)) : zero4;
        uint32_t k1 = k0 + k_step;
        uint4 w1 = (blo && k1 < sg.k_cols) ? ld_w(reinterpret_cast<const uint4*>(wlo + k1 + tid * 16u)) : zero4;
        st_pdl_wait();
        if (m_rows <= 8u) {
            for (uint32_t k = k0; k < sg.k_cols; k += k_step) {
                uint32_t k2 = k + 2u * k_step;
                uint4 w2 = (blo && k2 < sg.k_cols) ? ld_w(reinterpret_cast<const uint4*>(wlo + k2 + tid * 16u)) : zero4;
                const float4* xp = reinterpret_cast<const float4*>(xr0 + k + tid * 16u);
                float4 x0 = oka ? __ldg(xp + 0) : make_float4(0, 0, 0, 0);
                float4 x1 = oka ? __ldg(xp + 1) : make_float4(0, 0, 0, 0);
                float4 x2 = oka ? __ldg(xp + 2) : make_float4(0, 0, 0, 0);
                float4 x3 = oka ? __ldg(xp + 3) : make_float4(0, 0, 0, 0);
                st_mma_m16n8k16_f16(d0, d1, d2, d3, pack_f16x2_rn(x0.x, x0.y), 0u, pack_f16x2_rn(x0.z, x0.w), 0u,
                    decode_fp8x2_half2_bits(static_cast<uint16_t>(w0.x & 0xFFFFu)),
                    decode_fp8x2_half2_bits(static_cast<uint16_t>(w0.x >> 16)), d0, d1, d2, d3);
                st_mma_m16n8k16_f16(d0, d1, d2, d3, pack_f16x2_rn(x1.x, x1.y), 0u, pack_f16x2_rn(x1.z, x1.w), 0u,
                    decode_fp8x2_half2_bits(static_cast<uint16_t>(w0.y & 0xFFFFu)),
                    decode_fp8x2_half2_bits(static_cast<uint16_t>(w0.y >> 16)), d0, d1, d2, d3);
                st_mma_m16n8k16_f16(d0, d1, d2, d3, pack_f16x2_rn(x2.x, x2.y), 0u, pack_f16x2_rn(x2.z, x2.w), 0u,
                    decode_fp8x2_half2_bits(static_cast<uint16_t>(w0.z & 0xFFFFu)),
                    decode_fp8x2_half2_bits(static_cast<uint16_t>(w0.z >> 16)), d0, d1, d2, d3);
                st_mma_m16n8k16_f16(d0, d1, d2, d3, pack_f16x2_rn(x3.x, x3.y), 0u, pack_f16x2_rn(x3.z, x3.w), 0u,
                    decode_fp8x2_half2_bits(static_cast<uint16_t>(w0.w & 0xFFFFu)),
                    decode_fp8x2_half2_bits(static_cast<uint16_t>(w0.w >> 16)), d0, d1, d2, d3);
                w0 = w1;
                w1 = w2;
            }
        } else {
            for (uint32_t k = k0; k < sg.k_cols; k += k_step) {
                uint32_t k2 = k + 2u * k_step;
                uint4 w2 = (blo && k2 < sg.k_cols) ? ld_w(reinterpret_cast<const uint4*>(wlo + k2 + tid * 16u)) : zero4;
                const float4* xp0 = reinterpret_cast<const float4*>(xr0 + k + tid * 16u);
                const float4* xp1 = reinterpret_cast<const float4*>(xr1 + k + tid * 16u);
                uint32_t ww[4] = {w0.x, w0.y, w0.z, w0.w};
                #pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    float4 xa = oka ? __ldg(xp0 + s) : make_float4(0, 0, 0, 0);
                    float4 xb = okb ? __ldg(xp1 + s) : make_float4(0, 0, 0, 0);
                    st_mma_m16n8k16_f16(d0, d1, d2, d3,
                        pack_f16x2_rn(xa.x, xa.y), pack_f16x2_rn(xb.x, xb.y),
                        pack_f16x2_rn(xa.z, xa.w), pack_f16x2_rn(xb.z, xb.w),
                        decode_fp8x2_half2_bits(static_cast<uint16_t>(ww[s] & 0xFFFFu)),
                        decode_fp8x2_half2_bits(static_cast<uint16_t>(ww[s] >> 16)), d0, d1, d2, d3);
                }
                w0 = w1;
                w1 = w2;
            }
        }
    }
    if (kw > 1u) {
        __shared__ float4 s_red[8][32];
        if (m_rows <= 8u) {
            if (warp > 0u) s_red[warp][l] = make_float4(d0, d1, 0.0f, 0.0f);
            __syncthreads();
            if (warp != 0u) return;
            for (uint32_t w = 1u; w < kw; ++w) {
                float4 r = s_red[w][l];
                d0 += r.x;
                d1 += r.y;
            }
        } else {
            if (warp > 0u) s_red[warp][l] = make_float4(d0, d1, d2, d3);
            __syncthreads();
            if (warp != 0u) return;
            for (uint32_t w = 1u; w < kw; ++w) {
                float4 r = s_red[w][l];
                d0 += r.x; d1 += r.y; d2 += r.z; d3 += r.w;
            }
        }
    }
    uint32_t c0 = n_local + tid * 2u;
    uint32_t c1 = c0 + 1u;
    float sc0 = (c0 < sg.n_rows && sg.scale) ? __ldg(sg.scale + c0) : 1.0f;
    float sc1 = (c1 < sg.n_rows && sg.scale) ? __ldg(sg.scale + c1) : 1.0f;
    auto apply = [&](float v) -> float {
        if constexpr (APPLY_RELU2) {
            v = (v <= 0.0f) ? 0.0f : (clamp_scale * tanhf(v / clamp_scale));
            return v * v;
        } else {
            return v;
        }
    };
    if (oka) {
        float* yr = sg.y + static_cast<size_t>(g) * sg.n_rows;
        if (c0 < sg.n_rows) yr[c0] = apply(d0 * sc0);
        if (c1 < sg.n_rows) yr[c1] = apply(d1 * sc1);
    }
    if (okb) {
        float* yr = sg.y + static_cast<size_t>(g + 8u) * sg.n_rows;
        if (c0 < sg.n_rows) yr[c0] = apply(d2 * sc0);
        if (c1 < sg.n_rows) yr[c1] = apply(d3 * sc1);
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void smalltide_gemv_multi_wmma_n8(GemvMultiArgs a, uint32_t m_rows) {
    gemv_multi_wmma_n8_body<false, false>(a, m_rows, 0.0f);
}

extern "C" __global__ __launch_bounds__(256, 4) void smalltide_gemv_multi_wmma_n8_l2s(GemvMultiArgs a, uint32_t m_rows) {
    gemv_multi_wmma_n8_body<false, true>(a, m_rows, 0.0f);
}

extern "C" __global__ __launch_bounds__(256, 4) void smalltide_gemv_multi_wmma_n8_relu2(GemvMultiArgs a, uint32_t m_rows, float clamp_scale) {
    gemv_multi_wmma_n8_body<true, false>(a, m_rows, clamp_scale);
}

// Zero-SMEM, zero-barrier 4-warp/block N=8 multi-segment FP8 WMMA kernel for wide projections
// (`total_rows >= 4096`, e.g. `lm_head [248320, 2048]`, `Gdn QKV+Z [12288, 2048]`, `m_rows <= 16`).
// Each warp owns 8 independent output rows -> ZERO `__syncthreads()`, ZERO `s_red` SMEM, 3-ahead __ldg!
// Grid: (ceil(total_rows / 32), 1, 1), Block: 128.
template <bool APPLY_RELU2, bool L2_STREAM = false>
__device__ __forceinline__ void gemv_multi_wmma_n8_nw4_body(GemvMultiArgs a, uint32_t m_rows, float clamp_scale) {
    auto ld_w = [](const uint4* p) -> uint4 {
        if constexpr (L2_STREAM) { return st_ld_l2_evict_u4(p); } else { return __ldg(p); }
    };
    uint32_t warp = threadIdx.x >> 5, l = threadIdx.x & 31u;
    uint32_t g = l >> 2, tid = l & 3u;
    uint32_t n0 = (blockIdx.x * 4u + warp) * 8u;
    if (n0 >= a.total_rows) return;
    uint32_t si = 0u;
    #pragma unroll
    for (uint32_t i = 1u; i < 8u; ++i) {
        if (i < a.n_seg && n0 >= a.seg[i].row_start) si = i;
    }
    const GemvSeg sg = a.seg[si];
    uint32_t n_local = n0 - sg.row_start;
    uint32_t nl = n_local + g;
    bool blo = nl < sg.n_rows;
    const uint8_t* wlo = reinterpret_cast<const uint8_t*>(sg.w) + static_cast<size_t>(blo ? nl : 0u) * sg.k_cols;
    bool oka = g < m_rows;
    bool okb = (g + 8u) < m_rows;
    const float* xr0 = sg.x + static_cast<size_t>(oka ? g : 0u) * sg.k_cols;
    const float* xr1 = sg.x + static_cast<size_t>(okb ? (g + 8u) : 0u) * sg.k_cols;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    uint4 w0 = (blo && 0u < sg.k_cols) ? ld_w(reinterpret_cast<const uint4*>(wlo + tid * 16u)) : zero4;
    uint4 w1 = (blo && 64u < sg.k_cols) ? ld_w(reinterpret_cast<const uint4*>(wlo + 64u + tid * 16u)) : zero4;
    uint4 w2 = (blo && 128u < sg.k_cols) ? ld_w(reinterpret_cast<const uint4*>(wlo + 128u + tid * 16u)) : zero4;
    st_pdl_wait();
    if (m_rows <= 8u) {
        for (uint32_t k = 0u; k < sg.k_cols; k += 64u) {
            uint32_t k3 = k + 192u;
            uint4 w3 = (blo && k3 < sg.k_cols) ? ld_w(reinterpret_cast<const uint4*>(wlo + k3 + tid * 16u)) : zero4;
            const float4* xp = reinterpret_cast<const float4*>(xr0 + k + tid * 16u);
            float4 x0 = oka ? __ldg(xp + 0) : make_float4(0, 0, 0, 0);
            float4 x1 = oka ? __ldg(xp + 1) : make_float4(0, 0, 0, 0);
            float4 x2 = oka ? __ldg(xp + 2) : make_float4(0, 0, 0, 0);
            float4 x3 = oka ? __ldg(xp + 3) : make_float4(0, 0, 0, 0);
            st_mma_m16n8k16_f16(d0, d1, d2, d3, pack_f16x2_rn(x0.x, x0.y), 0u, pack_f16x2_rn(x0.z, x0.w), 0u,
                decode_fp8x2_half2_bits(static_cast<uint16_t>(w0.x & 0xFFFFu)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(w0.x >> 16)), d0, d1, d2, d3);
            st_mma_m16n8k16_f16(d0, d1, d2, d3, pack_f16x2_rn(x1.x, x1.y), 0u, pack_f16x2_rn(x1.z, x1.w), 0u,
                decode_fp8x2_half2_bits(static_cast<uint16_t>(w0.y & 0xFFFFu)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(w0.y >> 16)), d0, d1, d2, d3);
            st_mma_m16n8k16_f16(d0, d1, d2, d3, pack_f16x2_rn(x2.x, x2.y), 0u, pack_f16x2_rn(x2.z, x2.w), 0u,
                decode_fp8x2_half2_bits(static_cast<uint16_t>(w0.z & 0xFFFFu)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(w0.z >> 16)), d0, d1, d2, d3);
            st_mma_m16n8k16_f16(d0, d1, d2, d3, pack_f16x2_rn(x3.x, x3.y), 0u, pack_f16x2_rn(x3.z, x3.w), 0u,
                decode_fp8x2_half2_bits(static_cast<uint16_t>(w0.w & 0xFFFFu)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(w0.w >> 16)), d0, d1, d2, d3);
            w0 = w1;
            w1 = w2;
            w2 = w3;
        }
    } else {
        for (uint32_t k = 0u; k < sg.k_cols; k += 64u) {
            uint32_t k3 = k + 192u;
            uint4 w3 = (blo && k3 < sg.k_cols) ? ld_w(reinterpret_cast<const uint4*>(wlo + k3 + tid * 16u)) : zero4;
            const float4* xp0 = reinterpret_cast<const float4*>(xr0 + k + tid * 16u);
            const float4* xp1 = reinterpret_cast<const float4*>(xr1 + k + tid * 16u);
            uint32_t ww[4] = {w0.x, w0.y, w0.z, w0.w};
            #pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                float4 xa = oka ? __ldg(xp0 + s) : make_float4(0, 0, 0, 0);
                float4 xb = okb ? __ldg(xp1 + s) : make_float4(0, 0, 0, 0);
                st_mma_m16n8k16_f16(d0, d1, d2, d3,
                    pack_f16x2_rn(xa.x, xa.y), pack_f16x2_rn(xb.x, xb.y),
                    pack_f16x2_rn(xa.z, xa.w), pack_f16x2_rn(xb.z, xb.w),
                    decode_fp8x2_half2_bits(static_cast<uint16_t>(ww[s] & 0xFFFFu)),
                    decode_fp8x2_half2_bits(static_cast<uint16_t>(ww[s] >> 16)), d0, d1, d2, d3);
            }
            w0 = w1;
            w1 = w2;
            w2 = w3;
        }
    }
    uint32_t c0 = n_local + tid * 2u;
    uint32_t c1 = c0 + 1u;
    float sc0 = (c0 < sg.n_rows && sg.scale) ? __ldg(sg.scale + c0) : 1.0f;
    float sc1 = (c1 < sg.n_rows && sg.scale) ? __ldg(sg.scale + c1) : 1.0f;
    auto apply = [&](float v) -> float {
        if constexpr (APPLY_RELU2) {
            v = (v <= 0.0f) ? 0.0f : (clamp_scale * tanhf(v / clamp_scale));
            return v * v;
        } else {
            return v;
        }
    };
    if (oka) {
        float* yr = sg.y + static_cast<size_t>(g) * sg.n_rows;
        if (c0 < sg.n_rows) yr[c0] = apply(d0 * sc0);
        if (c1 < sg.n_rows) yr[c1] = apply(d1 * sc1);
    }
    if (okb) {
        float* yr = sg.y + static_cast<size_t>(g + 8u) * sg.n_rows;
        if (c0 < sg.n_rows) yr[c0] = apply(d2 * sc0);
        if (c1 < sg.n_rows) yr[c1] = apply(d3 * sc1);
    }
}

extern "C" __global__ __launch_bounds__(128, 6) void smalltide_gemv_multi_wmma_n8_nw4(GemvMultiArgs a, uint32_t m_rows) {
    gemv_multi_wmma_n8_nw4_body<false, false>(a, m_rows, 0.0f);
}

extern "C" __global__ __launch_bounds__(128, 6) void smalltide_gemv_multi_wmma_n8_nw4_l2s(GemvMultiArgs a, uint32_t m_rows) {
    gemv_multi_wmma_n8_nw4_body<false, true>(a, m_rows, 0.0f);
}

extern "C" __global__ __launch_bounds__(128, 6) void smalltide_gemv_multi_wmma_n8_nw4_relu2(GemvMultiArgs a, uint32_t m_rows, float clamp_scale) {
    gemv_multi_wmma_n8_nw4_body<true, false>(a, m_rows, clamp_scale);
}

// Transposed zero-SMEM, zero-barrier N=16 FP8 decode WMMA (`m_rows <= 8`, `k_cols % 64 == 0`, each `seg.n_rows % 16 == 0`).
// Swaps MMA operands to `A = W [16 output rows]`, `B = X [<= 8 batch rows]` so all 4 output accumulators (`d0..d3`)
// are productive: halves `x` global loads, halves FP32->FP16 conversions, and halves `mma.m16n8k16` instructions vs N=8!
// Grid: `(ceil(total_rows / (NW * 16)), 1, 1)`, Block: `NW * 32`.
template <uint32_t NW, bool APPLY_RELU2, bool L2_STREAM = false>
__device__ __forceinline__ void gemv_multi_wmma_n16_body(GemvMultiArgs a, uint32_t m_rows, float clamp_scale) {
    uint32_t warp = threadIdx.x >> 5, l = threadIdx.x & 31u;
    uint32_t g = l >> 2, tid = l & 3u;
    uint32_t n0 = (blockIdx.x * NW + warp) * 16u;
    if (n0 >= a.total_rows) return;
    uint32_t si = 0u;
    #pragma unroll
    for (uint32_t i = 1u; i < 8u; ++i) {
        if (i < a.n_seg && n0 >= a.seg[i].row_start) si = i;
    }
    const GemvSeg sg = a.seg[si];
    uint32_t n_local = n0 - sg.row_start;
    uint32_t nl = n_local + g;
    uint32_t nh = nl + 8u;
    bool blo = nl < sg.n_rows;
    bool bhi = nh < sg.n_rows;
    const uint8_t* wlo = reinterpret_cast<const uint8_t*>(sg.w) + static_cast<size_t>(blo ? nl : 0u) * sg.k_cols;
    const uint8_t* whi = reinterpret_cast<const uint8_t*>(sg.w) + static_cast<size_t>(bhi ? nh : 0u) * sg.k_cols;
    bool oka = g < m_rows;
    const float* xr0 = sg.x + static_cast<size_t>(oka ? g : 0u) * sg.k_cols;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (L2_STREAM) {
        if (((sg.k_cols & 127u) == 0u) && ((reinterpret_cast<uintptr_t>(sg.w) & 31u) == 0u)) {
            uint4 wl0a = zero4, wl0b = zero4, wh0a = zero4, wh0b = zero4;
            if (blo && 0u < sg.k_cols) st_ld_nc_efl2_256b_256(wlo + tid * 32u, wl0a, wl0b);
            if (bhi && 0u < sg.k_cols) st_ld_nc_efl2_256b_256(whi + tid * 32u, wh0a, wh0b);
            st_pdl_wait();
            auto mma_u4 = [&](const uint4& wl, const uint4& wh, const float4* xp) {
                uint32_t wlw[4] = {wl.x, wl.y, wl.z, wl.w};
                uint32_t whw[4] = {wh.x, wh.y, wh.z, wh.w};
                #pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    float4 xv = oka ? __ldg(xp + s) : make_float4(0, 0, 0, 0);
                    st_mma_m16n8k16_f16(d0, d1, d2, d3,
                        decode_fp8x2_half2_bits(static_cast<uint16_t>(wlw[s] & 0xFFFFu)),
                        decode_fp8x2_half2_bits(static_cast<uint16_t>(whw[s] & 0xFFFFu)),
                        decode_fp8x2_half2_bits(static_cast<uint16_t>(wlw[s] >> 16)),
                        decode_fp8x2_half2_bits(static_cast<uint16_t>(whw[s] >> 16)),
                        pack_f16x2_rn(xv.x, xv.y), pack_f16x2_rn(xv.z, xv.w), d0, d1, d2, d3);
                }
            };
            #pragma unroll 1
            for (uint32_t k = 0u; k < sg.k_cols; k += 128u) {
                uint4 wl1a = zero4, wl1b = zero4, wh1a = zero4, wh1b = zero4;
                uint32_t k1 = k + 128u;
                if (k1 < sg.k_cols) {
                    if (blo) st_ld_nc_efl2_256b_256(wlo + k1 + tid * 32u, wl1a, wl1b);
                    if (bhi) st_ld_nc_efl2_256b_256(whi + k1 + tid * 32u, wh1a, wh1b);
                }
                const float4* xp = reinterpret_cast<const float4*>(xr0 + k + tid * 32u);
                mma_u4(wl0a, wh0a, xp + 0);
                mma_u4(wl0b, wh0b, xp + 4);
                wl0a = wl1a; wl0b = wl1b; wh0a = wh1a; wh0b = wh1b;
            }
            uint32_t r0 = tid * 2u;
            uint32_t r1 = r0 + 1u;
            float sc_lo = (blo && sg.scale) ? __ldg(sg.scale + nl) : 1.0f;
            float sc_hi = (bhi && sg.scale) ? __ldg(sg.scale + nh) : 1.0f;
            auto apply = [&](float v) -> float {
                if constexpr (APPLY_RELU2) {
                    v = (v <= 0.0f) ? 0.0f : (clamp_scale * tanhf(v / clamp_scale));
                    return v * v;
                } else {
                    return v;
                }
            };
            if (r0 < m_rows) {
                float* yr = sg.y + static_cast<size_t>(r0) * sg.n_rows;
                if (blo) yr[nl] = apply(d0 * sc_lo);
                if (bhi) yr[nh] = apply(d2 * sc_hi);
            }
            if (r1 < m_rows) {
                float* yr = sg.y + static_cast<size_t>(r1) * sg.n_rows;
                if (blo) yr[nl] = apply(d1 * sc_lo);
                if (bhi) yr[nh] = apply(d3 * sc_hi);
            }
            return;
        }
    }
    uint4 wl0 = (blo && 0u < sg.k_cols) ? __ldg(reinterpret_cast<const uint4*>(wlo + tid * 16u)) : zero4;
    uint4 wh0 = (bhi && 0u < sg.k_cols) ? __ldg(reinterpret_cast<const uint4*>(whi + tid * 16u)) : zero4;
    uint4 wl1 = (blo && 64u < sg.k_cols) ? __ldg(reinterpret_cast<const uint4*>(wlo + 64u + tid * 16u)) : zero4;
    uint4 wh1 = (bhi && 64u < sg.k_cols) ? __ldg(reinterpret_cast<const uint4*>(whi + 64u + tid * 16u)) : zero4;
    st_pdl_wait();
    for (uint32_t k = 0u; k < sg.k_cols; k += 64u) {
        uint32_t k2 = k + 128u;
        uint4 wl2 = (blo && k2 < sg.k_cols) ? __ldg(reinterpret_cast<const uint4*>(wlo + k2 + tid * 16u)) : zero4;
        uint4 wh2 = (bhi && k2 < sg.k_cols) ? __ldg(reinterpret_cast<const uint4*>(whi + k2 + tid * 16u)) : zero4;
        const float4* xp = reinterpret_cast<const float4*>(xr0 + k + tid * 16u);
        float4 x0 = oka ? __ldg(xp + 0) : make_float4(0, 0, 0, 0);
        float4 x1 = oka ? __ldg(xp + 1) : make_float4(0, 0, 0, 0);
        float4 x2 = oka ? __ldg(xp + 2) : make_float4(0, 0, 0, 0);
        float4 x3 = oka ? __ldg(xp + 3) : make_float4(0, 0, 0, 0);

        st_mma_m16n8k16_f16(d0, d1, d2, d3,
            decode_fp8x2_half2_bits(static_cast<uint16_t>(wl0.x & 0xFFFFu)),
            decode_fp8x2_half2_bits(static_cast<uint16_t>(wh0.x & 0xFFFFu)),
            decode_fp8x2_half2_bits(static_cast<uint16_t>(wl0.x >> 16)),
            decode_fp8x2_half2_bits(static_cast<uint16_t>(wh0.x >> 16)),
            pack_f16x2_rn(x0.x, x0.y), pack_f16x2_rn(x0.z, x0.w), d0, d1, d2, d3);
        st_mma_m16n8k16_f16(d0, d1, d2, d3,
            decode_fp8x2_half2_bits(static_cast<uint16_t>(wl0.y & 0xFFFFu)),
            decode_fp8x2_half2_bits(static_cast<uint16_t>(wh0.y & 0xFFFFu)),
            decode_fp8x2_half2_bits(static_cast<uint16_t>(wl0.y >> 16)),
            decode_fp8x2_half2_bits(static_cast<uint16_t>(wh0.y >> 16)),
            pack_f16x2_rn(x1.x, x1.y), pack_f16x2_rn(x1.z, x1.w), d0, d1, d2, d3);
        st_mma_m16n8k16_f16(d0, d1, d2, d3,
            decode_fp8x2_half2_bits(static_cast<uint16_t>(wl0.z & 0xFFFFu)),
            decode_fp8x2_half2_bits(static_cast<uint16_t>(wh0.z & 0xFFFFu)),
            decode_fp8x2_half2_bits(static_cast<uint16_t>(wl0.z >> 16)),
            decode_fp8x2_half2_bits(static_cast<uint16_t>(wh0.z >> 16)),
            pack_f16x2_rn(x2.x, x2.y), pack_f16x2_rn(x2.z, x2.w), d0, d1, d2, d3);
        st_mma_m16n8k16_f16(d0, d1, d2, d3,
            decode_fp8x2_half2_bits(static_cast<uint16_t>(wl0.w & 0xFFFFu)),
            decode_fp8x2_half2_bits(static_cast<uint16_t>(wh0.w & 0xFFFFu)),
            decode_fp8x2_half2_bits(static_cast<uint16_t>(wl0.w >> 16)),
            decode_fp8x2_half2_bits(static_cast<uint16_t>(wh0.w >> 16)),
            pack_f16x2_rn(x3.x, x3.y), pack_f16x2_rn(x3.z, x3.w), d0, d1, d2, d3);

        wl0 = wl1; wh0 = wh1;
        wl1 = wl2; wh1 = wh2;
    }
    uint32_t r0 = tid * 2u;
    uint32_t r1 = r0 + 1u;
    float sc_lo = (blo && sg.scale) ? __ldg(sg.scale + nl) : 1.0f;
    float sc_hi = (bhi && sg.scale) ? __ldg(sg.scale + nh) : 1.0f;
    auto apply = [&](float v) -> float {
        if constexpr (APPLY_RELU2) {
            v = (v <= 0.0f) ? 0.0f : (clamp_scale * tanhf(v / clamp_scale));
            return v * v;
        } else {
            return v;
        }
    };
    if (r0 < m_rows) {
        float* yr = sg.y + static_cast<size_t>(r0) * sg.n_rows;
        if (blo) yr[nl] = apply(d0 * sc_lo);
        if (bhi) yr[nh] = apply(d2 * sc_hi);
    }
    if (r1 < m_rows) {
        float* yr = sg.y + static_cast<size_t>(r1) * sg.n_rows;
        if (blo) yr[nl] = apply(d1 * sc_lo);
        if (bhi) yr[nh] = apply(d3 * sc_hi);
    }
}

extern "C" __global__ __launch_bounds__(128, 6) void smalltide_gemv_multi_wmma_n16_nw4(GemvMultiArgs a, uint32_t m_rows) {
    gemv_multi_wmma_n16_body<4u, false, false>(a, m_rows, 0.0f);
}
extern "C" __global__ __launch_bounds__(128, 5) void smalltide_gemv_multi_wmma_n16_nw4_l2s(GemvMultiArgs a, uint32_t m_rows) {
    gemv_multi_wmma_n16_body<4u, false, true>(a, m_rows, 0.0f);
}
extern "C" __global__ __launch_bounds__(128, 6) void smalltide_gemv_multi_wmma_n16_nw4_relu2(GemvMultiArgs a, uint32_t m_rows, float clamp_scale) {
    gemv_multi_wmma_n16_body<4u, true>(a, m_rows, clamp_scale);
}
extern "C" __global__ __launch_bounds__(64, 8) void smalltide_gemv_multi_wmma_n16_nw2(GemvMultiArgs a, uint32_t m_rows) {
    gemv_multi_wmma_n16_body<2u, false, false>(a, m_rows, 0.0f);
}
extern "C" __global__ __launch_bounds__(64, 6) void smalltide_gemv_multi_wmma_n16_nw2_l2s(GemvMultiArgs a, uint32_t m_rows) {
    gemv_multi_wmma_n16_body<2u, false, true>(a, m_rows, 0.0f);
}
extern "C" __global__ __launch_bounds__(64, 8) void smalltide_gemv_multi_wmma_n16_nw2_relu2(GemvMultiArgs a, uint32_t m_rows, float clamp_scale) {
    gemv_multi_wmma_n16_body<2u, true>(a, m_rows, clamp_scale);
}

// Split-K transposed N=16 FP8 decode WMMA (`m_rows <= 16`, `k_cols % 64 == 0`, each `seg.n_rows % 16 == 0`).
// Saturates wide GPUs (e.g. 188 SMs on `N=3072` -> `3072 / 16 = 192` blocks) with `kw` warps/block splitting K
// while keeping the 2x `x`-load & MMA savings of transposed N=16! When `m_rows > 8`, reuses each FP8 weight load
// and decode across both `0..7` and `8..15` row halves. When `kw == 1`, skips SMEM reduction completely.
// Grid: `(ceil(total_rows / 16), 1, 1)`, Block: `kw * 32` (`kw` in 1..=8).
template <bool APPLY_RELU2, bool L2_STREAM = false, bool ALLOW_16 = false>
__device__ __forceinline__ void gemv_multi_wmma_n16_sk_body(GemvMultiArgs a, uint32_t m_rows, float clamp_scale) {
    uint32_t warp = threadIdx.x >> 5, l = threadIdx.x & 31u;
    uint32_t g = l >> 2, tid = l & 3u;
    uint32_t kw = blockDim.x >> 5;
    uint32_t n0 = blockIdx.x * 16u;
    if (n0 >= a.total_rows) return;
    uint32_t si = 0u;
    #pragma unroll
    for (uint32_t i = 1u; i < 8u; ++i) {
        if (i < a.n_seg && n0 >= a.seg[i].row_start) si = i;
    }
    const GemvSeg sg = a.seg[si];
    uint32_t n_local = n0 - sg.row_start;
    uint32_t nl = n_local + g;
    uint32_t nh = nl + 8u;
    bool blo = nl < sg.n_rows;
    bool bhi = nh < sg.n_rows;
    const uint8_t* wlo = reinterpret_cast<const uint8_t*>(sg.w) + static_cast<size_t>(blo ? nl : 0u) * sg.k_cols;
    const uint8_t* whi = reinterpret_cast<const uint8_t*>(sg.w) + static_cast<size_t>(bhi ? nh : 0u) * sg.k_cols;
    bool oka = g < m_rows;
    const float* xr0 = sg.x + static_cast<size_t>(oka ? g : 0u) * sg.k_cols;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    // Blackwell 256-bit EFL2 (`st_ld_efl2_256`, L1+L2 evict_first) saturates narrow unified-memory
    // GPUs (GB10 sm_121, 48 SMs, 24 MB L2) and streaming lm_head (`L2_STREAM == true`), while wide
    // discrete GPUs (RTX PRO 6000 sm_120, 188 SMs, 128 MB L2) keep full 1.4–1.6 TB/s GDDR7 throughput
    // on the 128-bit `__ldg` (`L2_STREAM == false`) path.
    bool use_256 = L2_STREAM && ((sg.k_cols & 127u) == 0u) && ((reinterpret_cast<uintptr_t>(sg.w) & 31u) == 0u);

    auto mma_fp8_u4 = [&](float& a0, float& a1, float& a2, float& a3,
                          const uint4& wl, const uint4& wh, const float4* xp, bool okx) {
        uint32_t wlw[4] = {wl.x, wl.y, wl.z, wl.w};
        uint32_t whw[4] = {wh.x, wh.y, wh.z, wh.w};
        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            float4 xv = okx ? __ldg(xp + s) : make_float4(0, 0, 0, 0);
            st_mma_m16n8k16_f16(a0, a1, a2, a3,
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wlw[s] & 0xFFFFu)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(whw[s] & 0xFFFFu)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wlw[s] >> 16)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(whw[s] >> 16)),
                pack_f16x2_rn(xv.x, xv.y), pack_f16x2_rn(xv.z, xv.w), a0, a1, a2, a3);
        }
    };

    if (use_256) {
        // Blackwell 256-bit EFL2 path: each lane loads 32 FP8 weights/row in ONE LDG.E.EF.EFL2.LTC256B.256!
        // Across tid=0..3 -> 128 contiguous bytes (full cache line) per row per K-step.
        uint32_t k_step = kw * 128u;
        uint32_t k0 = warp * 128u;
        if (k0 < sg.k_cols) {
            if constexpr (!ALLOW_16) {
                uint4 wl0a = zero4, wl0b = zero4, wh0a = zero4, wh0b = zero4;
                if (blo) st_ld_nc_efl2_256b_256(wlo + k0 + tid * 32u, wl0a, wl0b);
                if (bhi) st_ld_nc_efl2_256b_256(whi + k0 + tid * 32u, wh0a, wh0b);
                st_pdl_wait();
                for (uint32_t k = k0; k < sg.k_cols; k += k_step) {
                    uint32_t k1 = k + k_step;
                    uint4 wl1a = zero4, wl1b = zero4, wh1a = zero4, wh1b = zero4;
                    if (k1 < sg.k_cols) {
                        if (blo) st_ld_nc_efl2_256b_256(wlo + k1 + tid * 32u, wl1a, wl1b);
                        if (bhi) st_ld_nc_efl2_256b_256(whi + k1 + tid * 32u, wh1a, wh1b);
                    }
                    const float4* xp = reinterpret_cast<const float4*>(xr0 + k + tid * 32u);
                    mma_fp8_u4(d0, d1, d2, d3, wl0a, wh0a, xp + 0, oka);
                    mma_fp8_u4(d0, d1, d2, d3, wl0b, wh0b, xp + 4, oka);
                    wl0a = wl1a; wl0b = wl1b;
                    wh0a = wh1a; wh0b = wh1b;
                }
            } else {
                // ALLOW_16: 2-deep 256-bit EFL2 register software pipeline (same as !ALLOW_16)
                // to hide full LPDDR5X / GDDR7 latency; _r16 uses launch_bounds(256, 3) (REG <= 80, STACK: 0).
                bool okb = (g + 8u) < m_rows;
                const float* xr1 = sg.x + static_cast<size_t>(okb ? (g + 8u) : 0u) * sg.k_cols;
                uint4 wl0a = zero4, wl0b = zero4, wh0a = zero4, wh0b = zero4;
                if (blo) st_ld_nc_efl2_256b_256(wlo + k0 + tid * 32u, wl0a, wl0b);
                if (bhi) st_ld_nc_efl2_256b_256(whi + k0 + tid * 32u, wh0a, wh0b);
                st_pdl_wait();
                auto mma_pair_u4 = [&](const uint4& wl, const uint4& wh, const float4* p0, const float4* p1) {
                    uint32_t wlw[4] = {wl.x, wl.y, wl.z, wl.w};
                    uint32_t whw[4] = {wh.x, wh.y, wh.z, wh.w};
                    #pragma unroll
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        uint32_t a0 = decode_fp8x2_half2_bits(static_cast<uint16_t>(wlw[s] & 0xFFFFu));
                        uint32_t a1 = decode_fp8x2_half2_bits(static_cast<uint16_t>(whw[s] & 0xFFFFu));
                        uint32_t a2 = decode_fp8x2_half2_bits(static_cast<uint16_t>(wlw[s] >> 16));
                        uint32_t a3 = decode_fp8x2_half2_bits(static_cast<uint16_t>(whw[s] >> 16));
                        float4 xa = oka ? __ldg(p0 + s) : make_float4(0, 0, 0, 0);
                        st_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3,
                            pack_f16x2_rn(xa.x, xa.y), pack_f16x2_rn(xa.z, xa.w), d0, d1, d2, d3);
                        float4 xb = okb ? __ldg(p1 + s) : make_float4(0, 0, 0, 0);
                        st_mma_m16n8k16_f16(e0, e1, e2, e3, a0, a1, a2, a3,
                            pack_f16x2_rn(xb.x, xb.y), pack_f16x2_rn(xb.z, xb.w), e0, e1, e2, e3);
                    }
                };
                for (uint32_t k = k0; k < sg.k_cols; k += k_step) {
                    uint32_t k1 = k + k_step;
                    uint4 wl1a = zero4, wl1b = zero4, wh1a = zero4, wh1b = zero4;
                    if (k1 < sg.k_cols) {
                        if (blo) st_ld_nc_efl2_256b_256(wlo + k1 + tid * 32u, wl1a, wl1b);
                        if (bhi) st_ld_nc_efl2_256b_256(whi + k1 + tid * 32u, wh1a, wh1b);
                    }
                    const float4* xp0 = reinterpret_cast<const float4*>(xr0 + k + tid * 32u);
                    const float4* xp1 = reinterpret_cast<const float4*>(xr1 + k + tid * 32u);
                    mma_pair_u4(wl0a, wh0a, xp0 + 0, xp1 + 0);
                    mma_pair_u4(wl0b, wh0b, xp0 + 4, xp1 + 4);
                    wl0a = wl1a; wl0b = wl1b;
                    wh0a = wh1a; wh0b = wh1b;
                }
            }
        } else {
            st_pdl_wait();
        }
    } else {
        auto ld_w = [](const uint4* p) -> uint4 {
            if constexpr (L2_STREAM) { return st_ld_l2_evict_u4(p); } else { return __ldg(p); }
        };
        uint32_t k_step = kw * 64u;
        uint32_t k0 = warp * 64u;
        if (k0 < sg.k_cols) {
            if constexpr (!L2_STREAM) {
                // 3-deep 128-bit `__ldg` pipeline (restored from v0.4.3 `3340319`) for wide GDDR7 GPUs.
                uint4 wl0 = blo ? __ldg(reinterpret_cast<const uint4*>(wlo + k0 + tid * 16u)) : zero4;
                uint4 wh0 = bhi ? __ldg(reinterpret_cast<const uint4*>(whi + k0 + tid * 16u)) : zero4;
                uint32_t k1 = k0 + k_step;
                uint4 wl1 = (blo && k1 < sg.k_cols) ? __ldg(reinterpret_cast<const uint4*>(wlo + k1 + tid * 16u)) : zero4;
                uint4 wh1 = (bhi && k1 < sg.k_cols) ? __ldg(reinterpret_cast<const uint4*>(whi + k1 + tid * 16u)) : zero4;
                st_pdl_wait();
                if constexpr (!ALLOW_16) {
                    for (uint32_t k = k0; k < sg.k_cols; k += k_step) {
                        uint32_t k2 = k + 2u * k_step;
                        uint4 wl2 = (blo && k2 < sg.k_cols) ? __ldg(reinterpret_cast<const uint4*>(wlo + k2 + tid * 16u)) : zero4;
                        uint4 wh2 = (bhi && k2 < sg.k_cols) ? __ldg(reinterpret_cast<const uint4*>(whi + k2 + tid * 16u)) : zero4;
                        const float4* xp = reinterpret_cast<const float4*>(xr0 + k + tid * 16u);
                        float4 x0 = oka ? __ldg(xp + 0) : make_float4(0, 0, 0, 0);
                        float4 x1 = oka ? __ldg(xp + 1) : make_float4(0, 0, 0, 0);
                        float4 x2 = oka ? __ldg(xp + 2) : make_float4(0, 0, 0, 0);
                        float4 x3 = oka ? __ldg(xp + 3) : make_float4(0, 0, 0, 0);

                        st_mma_m16n8k16_f16(d0, d1, d2, d3,
                            decode_fp8x2_half2_bits(static_cast<uint16_t>(wl0.x & 0xFFFFu)),
                            decode_fp8x2_half2_bits(static_cast<uint16_t>(wh0.x & 0xFFFFu)),
                            decode_fp8x2_half2_bits(static_cast<uint16_t>(wl0.x >> 16)),
                            decode_fp8x2_half2_bits(static_cast<uint16_t>(wh0.x >> 16)),
                            pack_f16x2_rn(x0.x, x0.y), pack_f16x2_rn(x0.z, x0.w), d0, d1, d2, d3);
                        st_mma_m16n8k16_f16(d0, d1, d2, d3,
                            decode_fp8x2_half2_bits(static_cast<uint16_t>(wl0.y & 0xFFFFu)),
                            decode_fp8x2_half2_bits(static_cast<uint16_t>(wh0.y & 0xFFFFu)),
                            decode_fp8x2_half2_bits(static_cast<uint16_t>(wl0.y >> 16)),
                            decode_fp8x2_half2_bits(static_cast<uint16_t>(wh0.y >> 16)),
                            pack_f16x2_rn(x1.x, x1.y), pack_f16x2_rn(x1.z, x1.w), d0, d1, d2, d3);
                        st_mma_m16n8k16_f16(d0, d1, d2, d3,
                            decode_fp8x2_half2_bits(static_cast<uint16_t>(wl0.z & 0xFFFFu)),
                            decode_fp8x2_half2_bits(static_cast<uint16_t>(wh0.z & 0xFFFFu)),
                            decode_fp8x2_half2_bits(static_cast<uint16_t>(wl0.z >> 16)),
                            decode_fp8x2_half2_bits(static_cast<uint16_t>(wh0.z >> 16)),
                            pack_f16x2_rn(x2.x, x2.y), pack_f16x2_rn(x2.z, x2.w), d0, d1, d2, d3);
                        st_mma_m16n8k16_f16(d0, d1, d2, d3,
                            decode_fp8x2_half2_bits(static_cast<uint16_t>(wl0.w & 0xFFFFu)),
                            decode_fp8x2_half2_bits(static_cast<uint16_t>(wh0.w & 0xFFFFu)),
                            decode_fp8x2_half2_bits(static_cast<uint16_t>(wl0.w >> 16)),
                            decode_fp8x2_half2_bits(static_cast<uint16_t>(wh0.w >> 16)),
                            pack_f16x2_rn(x3.x, x3.y), pack_f16x2_rn(x3.z, x3.w), d0, d1, d2, d3);

                        wl0 = wl1; wh0 = wh1;
                        wl1 = wl2; wh1 = wh2;
                    }
                } else {
                    bool okb = (g + 8u) < m_rows;
                    const float* xr1 = sg.x + static_cast<size_t>(okb ? (g + 8u) : 0u) * sg.k_cols;
                    for (uint32_t k = k0; k < sg.k_cols; k += k_step) {
                        uint32_t k2 = k + 2u * k_step;
                        uint4 wl2 = (blo && k2 < sg.k_cols) ? __ldg(reinterpret_cast<const uint4*>(wlo + k2 + tid * 16u)) : zero4;
                        uint4 wh2 = (bhi && k2 < sg.k_cols) ? __ldg(reinterpret_cast<const uint4*>(whi + k2 + tid * 16u)) : zero4;
                        const float4* xp0 = reinterpret_cast<const float4*>(xr0 + k + tid * 16u);
                        const float4* xp1 = reinterpret_cast<const float4*>(xr1 + k + tid * 16u);
                        uint32_t wlw[4] = {wl0.x, wl0.y, wl0.z, wl0.w};
                        uint32_t whw[4] = {wh0.x, wh0.y, wh0.z, wh0.w};
                        #pragma unroll
                        for (uint32_t s = 0u; s < 4u; ++s) {
                            uint32_t a0 = decode_fp8x2_half2_bits(static_cast<uint16_t>(wlw[s] & 0xFFFFu));
                            uint32_t a1 = decode_fp8x2_half2_bits(static_cast<uint16_t>(whw[s] & 0xFFFFu));
                            uint32_t a2 = decode_fp8x2_half2_bits(static_cast<uint16_t>(wlw[s] >> 16));
                            uint32_t a3 = decode_fp8x2_half2_bits(static_cast<uint16_t>(whw[s] >> 16));
                            float4 xa = oka ? __ldg(xp0 + s) : make_float4(0, 0, 0, 0);
                            st_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3,
                                pack_f16x2_rn(xa.x, xa.y), pack_f16x2_rn(xa.z, xa.w), d0, d1, d2, d3);
                            float4 xb = okb ? __ldg(xp1 + s) : make_float4(0, 0, 0, 0);
                            st_mma_m16n8k16_f16(e0, e1, e2, e3, a0, a1, a2, a3,
                                pack_f16x2_rn(xb.x, xb.y), pack_f16x2_rn(xb.z, xb.w), e0, e1, e2, e3);
                        }
                        wl0 = wl1; wh0 = wh1;
                        wl1 = wl2; wh1 = wh2;
                    }
                }
            } else {
                // Keep 2-deep/1-deep unaligned fallback for `L2_STREAM == true` so `_l2s` stays `STACK: 0`.
                uint4 wl0 = blo ? ld_w(reinterpret_cast<const uint4*>(wlo + k0 + tid * 16u)) : zero4;
                uint4 wh0 = bhi ? ld_w(reinterpret_cast<const uint4*>(whi + k0 + tid * 16u)) : zero4;
                st_pdl_wait();
                if constexpr (!ALLOW_16) {
                    for (uint32_t k = k0; k < sg.k_cols; k += k_step) {
                        uint32_t k1 = k + k_step;
                        uint4 wl1 = (blo && k1 < sg.k_cols) ? ld_w(reinterpret_cast<const uint4*>(wlo + k1 + tid * 16u)) : zero4;
                        uint4 wh1 = (bhi && k1 < sg.k_cols) ? ld_w(reinterpret_cast<const uint4*>(whi + k1 + tid * 16u)) : zero4;
                        const float4* xp = reinterpret_cast<const float4*>(xr0 + k + tid * 16u);
                        mma_fp8_u4(d0, d1, d2, d3, wl0, wh0, xp, oka);
                        wl0 = wl1; wh0 = wh1;
                    }
                } else {
                    bool okb = (g + 8u) < m_rows;
                    const float* xr1 = sg.x + static_cast<size_t>(okb ? (g + 8u) : 0u) * sg.k_cols;
                    for (uint32_t k = k0; k < sg.k_cols; k += k_step) {
                        const float4* xp0 = reinterpret_cast<const float4*>(xr0 + k + tid * 16u);
                        const float4* xp1 = reinterpret_cast<const float4*>(xr1 + k + tid * 16u);
                        uint32_t wlw[4] = {wl0.x, wl0.y, wl0.z, wl0.w};
                        uint32_t whw[4] = {wh0.x, wh0.y, wh0.z, wh0.w};
                        #pragma unroll
                        for (uint32_t s = 0u; s < 4u; ++s) {
                            uint32_t a0 = decode_fp8x2_half2_bits(static_cast<uint16_t>(wlw[s] & 0xFFFFu));
                            uint32_t a1 = decode_fp8x2_half2_bits(static_cast<uint16_t>(whw[s] & 0xFFFFu));
                            uint32_t a2 = decode_fp8x2_half2_bits(static_cast<uint16_t>(wlw[s] >> 16));
                            uint32_t a3 = decode_fp8x2_half2_bits(static_cast<uint16_t>(whw[s] >> 16));
                            float4 xa = oka ? __ldg(xp0 + s) : make_float4(0, 0, 0, 0);
                            st_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3,
                                pack_f16x2_rn(xa.x, xa.y), pack_f16x2_rn(xa.z, xa.w), d0, d1, d2, d3);
                            float4 xb = okb ? __ldg(xp1 + s) : make_float4(0, 0, 0, 0);
                            st_mma_m16n8k16_f16(e0, e1, e2, e3, a0, a1, a2, a3,
                                pack_f16x2_rn(xb.x, xb.y), pack_f16x2_rn(xb.z, xb.w), e0, e1, e2, e3);
                        }
                        uint32_t k1 = k + k_step;
                        if (k1 < sg.k_cols) {
                            wl0 = blo ? ld_w(reinterpret_cast<const uint4*>(wlo + k1 + tid * 16u)) : zero4;
                            wh0 = bhi ? ld_w(reinterpret_cast<const uint4*>(whi + k1 + tid * 16u)) : zero4;
                        }
                    }
                }
            }
        } else {
            st_pdl_wait();
        }
    }
    if (kw > 1u) {
        __shared__ float4 s_red[8][32];
        if constexpr (!ALLOW_16) {
            if (warp > 0u) s_red[warp][l] = make_float4(d0, d1, d2, d3);
            __syncthreads();
            if (warp != 0u) return;
            for (uint32_t w = 1u; w < kw; ++w) {
                float4 r = s_red[w][l];
                d0 += r.x; d1 += r.y; d2 += r.z; d3 += r.w;
            }
        } else {
            if (warp > 0u) s_red[warp][l] = make_float4(d0, d1, d2, d3);
            __syncthreads();
            if (warp == 0u) {
                for (uint32_t w = 1u; w < kw; ++w) {
                    float4 r = s_red[w][l];
                    d0 += r.x; d1 += r.y; d2 += r.z; d3 += r.w;
                }
            }
            __syncthreads();
            if (warp > 0u) s_red[warp][l] = make_float4(e0, e1, e2, e3);
            __syncthreads();
            if (warp != 0u) return;
            for (uint32_t w = 1u; w < kw; ++w) {
                float4 r = s_red[w][l];
                e0 += r.x; e1 += r.y; e2 += r.z; e3 += r.w;
            }
        }
    }
    uint32_t r0 = tid * 2u;
    uint32_t r1 = r0 + 1u;
    float sc_lo = (blo && sg.scale) ? __ldg(sg.scale + nl) : 1.0f;
    float sc_hi = (bhi && sg.scale) ? __ldg(sg.scale + nh) : 1.0f;
    auto apply = [&](float v) -> float {
        if constexpr (APPLY_RELU2) {
            v = (v <= 0.0f) ? 0.0f : (clamp_scale * tanhf(v / clamp_scale));
            return v * v;
        } else {
            return v;
        }
    };
    if (r0 < m_rows) {
        float* yr = sg.y + static_cast<size_t>(r0) * sg.n_rows;
        if (blo) yr[nl] = apply(d0 * sc_lo);
        if (bhi) yr[nh] = apply(d2 * sc_hi);
    }
    if (r1 < m_rows) {
        float* yr = sg.y + static_cast<size_t>(r1) * sg.n_rows;
        if (blo) yr[nl] = apply(d1 * sc_lo);
        if (bhi) yr[nh] = apply(d3 * sc_hi);
    }
    if constexpr (ALLOW_16) {
        if (m_rows > 8u) {
            uint32_t r2 = r0 + 8u;
            uint32_t r3 = r1 + 8u;
            if (r2 < m_rows) {
                float* yr = sg.y + static_cast<size_t>(r2) * sg.n_rows;
                if (blo) yr[nl] = apply(e0 * sc_lo);
                if (bhi) yr[nh] = apply(e2 * sc_hi);
            }
            if (r3 < m_rows) {
                float* yr = sg.y + static_cast<size_t>(r3) * sg.n_rows;
                if (blo) yr[nl] = apply(e1 * sc_lo);
                if (bhi) yr[nh] = apply(e3 * sc_hi);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void smalltide_gemv_multi_wmma_n16_sk(GemvMultiArgs a, uint32_t m_rows) {
    gemv_multi_wmma_n16_sk_body<false, false, false>(a, m_rows, 0.0f);
}
extern "C" __global__ __launch_bounds__(256, 2) void smalltide_gemv_multi_wmma_n16_sk_r16(GemvMultiArgs a, uint32_t m_rows) {
    gemv_multi_wmma_n16_sk_body<false, false, true>(a, m_rows, 0.0f);
}
extern "C" __global__ __launch_bounds__(256, 4) void smalltide_gemv_multi_wmma_n16_sk_l2s(GemvMultiArgs a, uint32_t m_rows) {
    gemv_multi_wmma_n16_sk_body<false, true, false>(a, m_rows, 0.0f);
}
extern "C" __global__ __launch_bounds__(256, 2) void smalltide_gemv_multi_wmma_n16_sk_l2s_r16(GemvMultiArgs a, uint32_t m_rows) {
    gemv_multi_wmma_n16_sk_body<false, true, true>(a, m_rows, 0.0f);
}

// Wave 4A: Zero-Shuffle Native FP8 `m16n8k32` Multi-Segment Decode/Verify GEMV (sm_89+ / Blackwell).
// Uses K-permutation invariance: lane `t4 = (lane & 3)` loads 32 contiguous FP8 bytes of W via
// `st_ld_nc_efl2_256b_256` and 32 contiguous FP8 bytes of pre-quantized `x8` via `__ldg`, feeding
// 4 native `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` directly with ZERO warp shuffles,
// ZERO FP8->FP16 decode, and ZERO F32->FP16 pack! Achieves 241-249 GB/s (1.84x-2.83x faster at M=9..16).
#if __CUDA_ARCH__ >= 890
static __device__ __forceinline__ void w4a_mma_m16n8k32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}
#endif

template <bool CLAMPED_RELU2>
__device__ __forceinline__ float w4a_apply_act(float v, float clamp_scale) {
    if constexpr (CLAMPED_RELU2) {
        if (v <= 0.0f) return 0.0f;
        float c = clamp_scale * tanhf(v / clamp_scale);
        return c * c;
    } else {
        (void)clamp_scale;
        return v;
    }
}

template <bool CLAMPED_RELU2>
__device__ __forceinline__ void gemv_multi_fp8_tc_n16_sk_r16_body(
    GemvMultiArgs a,
    const uint8_t* __restrict__ x8,
    const float* __restrict__ x_sc,
    uint32_t m_rows,
    float clamp_scale
) {
#if __CUDA_ARCH__ >= 890
    uint32_t warp = threadIdx.x >> 5, l = threadIdx.x & 31u;
    uint32_t g = l >> 2, t4 = l & 3u;
    uint32_t kw = blockDim.x >> 5;
    uint32_t n0 = blockIdx.x * 16u;
    if (n0 >= a.total_rows) return;
    uint32_t si = 0u;
    #pragma unroll
    for (uint32_t i = 1u; i < 8u; ++i) {
        if (i < a.n_seg && n0 >= a.seg[i].row_start) si = i;
    }
    const GemvSeg sg = a.seg[si];
    uint32_t n_local = n0 - sg.row_start;
    uint32_t nl = n_local + g, nh = nl + 8u;
    bool blo = nl < sg.n_rows, bhi = nh < sg.n_rows;
    const uint8_t* wlo = reinterpret_cast<const uint8_t*>(sg.w) + static_cast<size_t>(blo ? nl : 0u) * sg.k_cols;
    const uint8_t* whi = reinterpret_cast<const uint8_t*>(sg.w) + static_cast<size_t>(bhi ? nh : 0u) * sg.k_cols;
    bool oka = g < m_rows;
    bool okb = (g + 8u) < m_rows;
    const uint8_t* xr0 = x8 + static_cast<size_t>(oka ? g : 0u) * sg.k_cols;
    const uint8_t* xr1 = x8 + static_cast<size_t>(okb ? (g + 8u) : 0u) * sg.k_cols;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    uint32_t k_step = kw * 128u;
    uint32_t k0 = warp * 128u;
    if (k0 < sg.k_cols) {
        uint4 wla = zero4, wlb = zero4, wha = zero4, whb = zero4;
        if (blo) st_ld_nc_efl2_256b_256(wlo + k0 + t4 * 32u, wla, wlb);
        if (bhi) st_ld_nc_efl2_256b_256(whi + k0 + t4 * 32u, wha, whb);
        st_pdl_wait();
        for (uint32_t k = k0; k < sg.k_cols; k += k_step) {
            uint32_t k1 = k + k_step;
            uint4 nwla = zero4, nwlb = zero4, nwha = zero4, nwhb = zero4;
            if (k1 < sg.k_cols) {
                if (blo) st_ld_nc_efl2_256b_256(wlo + k1 + t4 * 32u, nwla, nwlb);
                if (bhi) st_ld_nc_efl2_256b_256(whi + k1 + t4 * 32u, nwha, nwhb);
            }
            uint32_t kb = k + t4 * 32u;
            uint4 xa0 = oka ? __ldg(reinterpret_cast<const uint4*>(xr0 + kb)) : zero4;
            uint4 xb0 = oka ? __ldg(reinterpret_cast<const uint4*>(xr0 + kb + 16u)) : zero4;
            w4a_mma_m16n8k32_e4m3(d0, d1, d2, d3, wla.x, wha.x, wla.y, wha.y, xa0.x, xa0.y);
            w4a_mma_m16n8k32_e4m3(d0, d1, d2, d3, wla.z, wha.z, wla.w, wha.w, xa0.z, xa0.w);
            w4a_mma_m16n8k32_e4m3(d0, d1, d2, d3, wlb.x, whb.x, wlb.y, whb.y, xb0.x, xb0.y);
            w4a_mma_m16n8k32_e4m3(d0, d1, d2, d3, wlb.z, whb.z, wlb.w, whb.w, xb0.z, xb0.w);
            uint4 xa1 = okb ? __ldg(reinterpret_cast<const uint4*>(xr1 + kb)) : zero4;
            uint4 xb1 = okb ? __ldg(reinterpret_cast<const uint4*>(xr1 + kb + 16u)) : zero4;
            w4a_mma_m16n8k32_e4m3(e0, e1, e2, e3, wla.x, wha.x, wla.y, wha.y, xa1.x, xa1.y);
            w4a_mma_m16n8k32_e4m3(e0, e1, e2, e3, wla.z, wha.z, wla.w, wha.w, xa1.z, xa1.w);
            w4a_mma_m16n8k32_e4m3(e0, e1, e2, e3, wlb.x, whb.x, wlb.y, whb.y, xb1.x, xb1.y);
            w4a_mma_m16n8k32_e4m3(e0, e1, e2, e3, wlb.z, whb.z, wlb.w, whb.w, xb1.z, xb1.w);
            wla = nwla; wlb = nwlb; wha = nwha; whb = nwhb;
        }
    } else {
        st_pdl_wait();
    }

    __shared__ float4 s_red[8][32];
    __shared__ float4 s_red2[8][32];
    if (kw > 1u) {
        s_red[warp][l] = make_float4(d0, d1, d2, d3);
        s_red2[warp][l] = make_float4(e0, e1, e2, e3);
        __syncthreads();
        if (warp != 0u) return;
        for (uint32_t w_i = 1u; w_i < kw; ++w_i) {
            float4 v = s_red[w_i][l];
            d0 += v.x; d1 += v.y; d2 += v.z; d3 += v.w;
            float4 v2 = s_red2[w_i][l];
            e0 += v2.x; e1 += v2.y; e2 += v2.z; e3 += v2.w;
        }
    }
    if (warp == 0u) {
        float sc_lo = blo ? (sg.scale ? __ldg(sg.scale + nl) : 1.0f) : 0.0f;
        float sc_hi = bhi ? (sg.scale ? __ldg(sg.scale + nh) : 1.0f) : 0.0f;
        uint32_t r0 = t4 * 2u, r1 = r0 + 1u;
        if (r0 < m_rows) {
            float xs = __ldg(x_sc + r0);
            float* yr = sg.y + static_cast<size_t>(r0) * sg.n_rows;
            if (blo) yr[nl] = w4a_apply_act<CLAMPED_RELU2>(d0 * (sc_lo * xs), clamp_scale);
            if (bhi) yr[nh] = w4a_apply_act<CLAMPED_RELU2>(d2 * (sc_hi * xs), clamp_scale);
        }
        if (r1 < m_rows) {
            float xs = __ldg(x_sc + r1);
            float* yr = sg.y + static_cast<size_t>(r1) * sg.n_rows;
            if (blo) yr[nl] = w4a_apply_act<CLAMPED_RELU2>(d1 * (sc_lo * xs), clamp_scale);
            if (bhi) yr[nh] = w4a_apply_act<CLAMPED_RELU2>(d3 * (sc_hi * xs), clamp_scale);
        }
        uint32_t r2 = r0 + 8u, r3 = r1 + 8u;
        if (r2 < m_rows) {
            float xs = __ldg(x_sc + r2);
            float* yr = sg.y + static_cast<size_t>(r2) * sg.n_rows;
            if (blo) yr[nl] = w4a_apply_act<CLAMPED_RELU2>(e0 * (sc_lo * xs), clamp_scale);
            if (bhi) yr[nh] = w4a_apply_act<CLAMPED_RELU2>(e2 * (sc_hi * xs), clamp_scale);
        }
        if (r3 < m_rows) {
            float xs = __ldg(x_sc + r3);
            float* yr = sg.y + static_cast<size_t>(r3) * sg.n_rows;
            if (blo) yr[nl] = w4a_apply_act<CLAMPED_RELU2>(e1 * (sc_lo * xs), clamp_scale);
            if (bhi) yr[nh] = w4a_apply_act<CLAMPED_RELU2>(e3 * (sc_hi * xs), clamp_scale);
        }
    }
#else
    (void)a; (void)x8; (void)x_sc; (void)m_rows; (void)clamp_scale;
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_gemv_multi_fp8_tc_n16_sk_l2s_r16(
    GemvMultiArgs a,
    const uint8_t* __restrict__ x8,
    const float* __restrict__ x_sc,
    uint32_t m_rows
) {
    gemv_multi_fp8_tc_n16_sk_r16_body<false>(a, x8, x_sc, m_rows, 0.0f);
}

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_gemv_multi_fp8_tc_n16_sk_relu2_l2s_r16(
    GemvMultiArgs a,
    const uint8_t* __restrict__ x8,
    const float* __restrict__ x_sc,
    uint32_t m_rows,
    float clamp_scale
) {
    gemv_multi_fp8_tc_n16_sk_r16_body<true>(a, x8, x_sc, m_rows, clamp_scale);
}

// 4 warps/CTA x 16 rows = 64 rows/CTA, 0 SMEM, 0 __syncthreads()!
template <bool CLAMPED_RELU2>
__device__ __forceinline__ void gemv_multi_fp8_tc_n16_nw4_r16_body(
    GemvMultiArgs a,
    const uint8_t* __restrict__ x8,
    const float* __restrict__ x_sc,
    uint32_t m_rows,
    float clamp_scale
) {
#if __CUDA_ARCH__ >= 890
    uint32_t warp = threadIdx.x >> 5, l = threadIdx.x & 31u;
    uint32_t g = l >> 2, t4 = l & 3u;
    uint32_t n0 = blockIdx.x * 64u + warp * 16u;
    if (n0 >= a.total_rows) return;
    uint32_t si = 0u;
    #pragma unroll
    for (uint32_t i = 1u; i < 8u; ++i) {
        if (i < a.n_seg && n0 >= a.seg[i].row_start) si = i;
    }
    const GemvSeg sg = a.seg[si];
    uint32_t n_local = n0 - sg.row_start;
    uint32_t nl = n_local + g, nh = nl + 8u;
    bool blo = nl < sg.n_rows, bhi = nh < sg.n_rows;
    const uint8_t* wlo = reinterpret_cast<const uint8_t*>(sg.w) + static_cast<size_t>(blo ? nl : 0u) * sg.k_cols;
    const uint8_t* whi = reinterpret_cast<const uint8_t*>(sg.w) + static_cast<size_t>(bhi ? nh : 0u) * sg.k_cols;
    bool oka = g < m_rows;
    bool okb = (g + 8u) < m_rows;
    const uint8_t* xr0 = x8 + static_cast<size_t>(oka ? g : 0u) * sg.k_cols;
    const uint8_t* xr1 = x8 + static_cast<size_t>(okb ? (g + 8u) : 0u) * sg.k_cols;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    uint4 wla = zero4, wlb = zero4, wha = zero4, whb = zero4;
    if (blo) st_ld_nc_efl2_256b_256(wlo + t4 * 32u, wla, wlb);
    if (bhi) st_ld_nc_efl2_256b_256(whi + t4 * 32u, wha, whb);
    st_pdl_wait();
    for (uint32_t k = 0u; k < sg.k_cols; k += 128u) {
        uint32_t k1 = k + 128u;
        uint4 nwla = zero4, nwlb = zero4, nwha = zero4, nwhb = zero4;
        if (k1 < sg.k_cols) {
            if (blo) st_ld_nc_efl2_256b_256(wlo + k1 + t4 * 32u, nwla, nwlb);
            if (bhi) st_ld_nc_efl2_256b_256(whi + k1 + t4 * 32u, nwha, nwhb);
        }
        uint32_t kb = k + t4 * 32u;
        uint4 xa0 = oka ? __ldg(reinterpret_cast<const uint4*>(xr0 + kb)) : zero4;
        uint4 xb0 = oka ? __ldg(reinterpret_cast<const uint4*>(xr0 + kb + 16u)) : zero4;
        w4a_mma_m16n8k32_e4m3(d0, d1, d2, d3, wla.x, wha.x, wla.y, wha.y, xa0.x, xa0.y);
        w4a_mma_m16n8k32_e4m3(d0, d1, d2, d3, wla.z, wha.z, wla.w, wha.w, xa0.z, xa0.w);
        w4a_mma_m16n8k32_e4m3(d0, d1, d2, d3, wlb.x, whb.x, wlb.y, whb.y, xb0.x, xb0.y);
        w4a_mma_m16n8k32_e4m3(d0, d1, d2, d3, wlb.z, whb.z, wlb.w, whb.w, xb0.z, xb0.w);
        uint4 xa1 = okb ? __ldg(reinterpret_cast<const uint4*>(xr1 + kb)) : zero4;
        uint4 xb1 = okb ? __ldg(reinterpret_cast<const uint4*>(xr1 + kb + 16u)) : zero4;
        w4a_mma_m16n8k32_e4m3(e0, e1, e2, e3, wla.x, wha.x, wla.y, wha.y, xa1.x, xa1.y);
        w4a_mma_m16n8k32_e4m3(e0, e1, e2, e3, wla.z, wha.z, wla.w, wha.w, xa1.z, xa1.w);
        w4a_mma_m16n8k32_e4m3(e0, e1, e2, e3, wlb.x, whb.x, wlb.y, whb.y, xb1.x, xb1.y);
        w4a_mma_m16n8k32_e4m3(e0, e1, e2, e3, wlb.z, whb.z, wlb.w, whb.w, xb1.z, xb1.w);
        wla = nwla; wlb = nwlb; wha = nwha; whb = nwhb;
    }

    float sc_lo = blo ? (sg.scale ? __ldg(sg.scale + nl) : 1.0f) : 0.0f;
    float sc_hi = bhi ? (sg.scale ? __ldg(sg.scale + nh) : 1.0f) : 0.0f;
    uint32_t r0 = t4 * 2u, r1 = r0 + 1u;
    if (r0 < m_rows) {
        float xs = __ldg(x_sc + r0);
        float* yr = sg.y + static_cast<size_t>(r0) * sg.n_rows;
        if (blo) yr[nl] = w4a_apply_act<CLAMPED_RELU2>(d0 * (sc_lo * xs), clamp_scale);
        if (bhi) yr[nh] = w4a_apply_act<CLAMPED_RELU2>(d2 * (sc_hi * xs), clamp_scale);
    }
    if (r1 < m_rows) {
        float xs = __ldg(x_sc + r1);
        float* yr = sg.y + static_cast<size_t>(r1) * sg.n_rows;
        if (blo) yr[nl] = w4a_apply_act<CLAMPED_RELU2>(d1 * (sc_lo * xs), clamp_scale);
        if (bhi) yr[nh] = w4a_apply_act<CLAMPED_RELU2>(d3 * (sc_hi * xs), clamp_scale);
    }
    uint32_t r2 = r0 + 8u, r3 = r1 + 8u;
    if (r2 < m_rows) {
        float xs = __ldg(x_sc + r2);
        float* yr = sg.y + static_cast<size_t>(r2) * sg.n_rows;
        if (blo) yr[nl] = w4a_apply_act<CLAMPED_RELU2>(e0 * (sc_lo * xs), clamp_scale);
        if (bhi) yr[nh] = w4a_apply_act<CLAMPED_RELU2>(e2 * (sc_hi * xs), clamp_scale);
    }
    if (r3 < m_rows) {
        float xs = __ldg(x_sc + r3);
        float* yr = sg.y + static_cast<size_t>(r3) * sg.n_rows;
        if (blo) yr[nl] = w4a_apply_act<CLAMPED_RELU2>(e1 * (sc_lo * xs), clamp_scale);
        if (bhi) yr[nh] = w4a_apply_act<CLAMPED_RELU2>(e3 * (sc_hi * xs), clamp_scale);
    }
#else
    (void)a; (void)x8; (void)x_sc; (void)m_rows; (void)clamp_scale;
#endif
}


// Wave 4E.1: Dedicated m_rows <= 8 FP8 TC GEMV (`REG:64, STACK:0`, 6+ blocks/SM, zero okb waste!).
template <bool CLAMPED_RELU2>
__device__ __forceinline__ void gemv_multi_fp8_tc_n16_nw4_r8_body(
    GemvMultiArgs a,
    const uint8_t* __restrict__ x8,
    const float* __restrict__ x_sc,
    uint32_t m_rows,
    float clamp_scale
) {
#if __CUDA_ARCH__ >= 890
    uint32_t warp = threadIdx.x >> 5, l = threadIdx.x & 31u;
    uint32_t g = l >> 2, t4 = l & 3u;
    uint32_t n0 = blockIdx.x * 64u + warp * 16u;
    if (n0 >= a.total_rows) return;
    uint32_t si = 0u;
    #pragma unroll
    for (uint32_t i = 1u; i < 8u; ++i) {
        if (i < a.n_seg && n0 >= a.seg[i].row_start) si = i;
    }
    const GemvSeg sg = a.seg[si];
    uint32_t n_local = n0 - sg.row_start;
    uint32_t nl = n_local + g, nh = nl + 8u;
    bool blo = nl < sg.n_rows, bhi = nh < sg.n_rows;
    const uint8_t* wlo = reinterpret_cast<const uint8_t*>(sg.w) + static_cast<size_t>(blo ? nl : 0u) * sg.k_cols;
    const uint8_t* whi = reinterpret_cast<const uint8_t*>(sg.w) + static_cast<size_t>(bhi ? nh : 0u) * sg.k_cols;
    bool oka = g < m_rows;
    const uint8_t* xr0 = x8 + static_cast<size_t>(oka ? g : 0u) * sg.k_cols;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    uint4 wla = zero4, wlb = zero4, wha = zero4, whb = zero4;
    if (blo) st_ld_nc_efl2_256b_256(wlo + t4 * 32u, wla, wlb);
    if (bhi) st_ld_nc_efl2_256b_256(whi + t4 * 32u, wha, whb);
    st_pdl_wait();
    #pragma unroll 1
    for (uint32_t k = 0u; k < sg.k_cols; k += 128u) {
        uint32_t k1 = k + 128u;
        uint4 nwla = zero4, nwlb = zero4, nwha = zero4, nwhb = zero4;
        if (k1 < sg.k_cols) {
            if (blo) st_ld_nc_efl2_256b_256(wlo + k1 + t4 * 32u, nwla, nwlb);
            if (bhi) st_ld_nc_efl2_256b_256(whi + k1 + t4 * 32u, nwha, nwhb);
        }
        uint32_t kb = k + t4 * 32u;
        uint4 xa0 = oka ? __ldg(reinterpret_cast<const uint4*>(xr0 + kb)) : zero4;
        uint4 xb0 = oka ? __ldg(reinterpret_cast<const uint4*>(xr0 + kb + 16u)) : zero4;
        w4a_mma_m16n8k32_e4m3(d0, d1, d2, d3, wla.x, wha.x, wla.y, wha.y, xa0.x, xa0.y);
        w4a_mma_m16n8k32_e4m3(d0, d1, d2, d3, wla.z, wha.z, wla.w, wha.w, xa0.z, xa0.w);
        w4a_mma_m16n8k32_e4m3(d0, d1, d2, d3, wlb.x, whb.x, wlb.y, whb.y, xb0.x, xb0.y);
        w4a_mma_m16n8k32_e4m3(d0, d1, d2, d3, wlb.z, whb.z, wlb.w, whb.w, xb0.z, xb0.w);
        wla = nwla; wlb = nwlb; wha = nwha; whb = nwhb;
    }

    float sc_lo = blo ? (sg.scale ? __ldg(sg.scale + nl) : 1.0f) : 0.0f;
    float sc_hi = bhi ? (sg.scale ? __ldg(sg.scale + nh) : 1.0f) : 0.0f;
    uint32_t r0 = t4 * 2u, r1 = r0 + 1u;
    if (r0 < m_rows) {
        float xs = __ldg(x_sc + r0);
        float* yr = sg.y + static_cast<size_t>(r0) * sg.n_rows;
        if (blo) yr[nl] = w4a_apply_act<CLAMPED_RELU2>(d0 * (sc_lo * xs), clamp_scale);
        if (bhi) yr[nh] = w4a_apply_act<CLAMPED_RELU2>(d2 * (sc_hi * xs), clamp_scale);
    }
    if (r1 < m_rows) {
        float xs = __ldg(x_sc + r1);
        float* yr = sg.y + static_cast<size_t>(r1) * sg.n_rows;
        if (blo) yr[nl] = w4a_apply_act<CLAMPED_RELU2>(d1 * (sc_lo * xs), clamp_scale);
        if (bhi) yr[nh] = w4a_apply_act<CLAMPED_RELU2>(d3 * (sc_hi * xs), clamp_scale);
    }
#else
    (void)a; (void)x8; (void)x_sc; (void)m_rows; (void)clamp_scale;
#endif
}

extern "C" __global__ __launch_bounds__(128, 6) void smalltide_gemv_multi_fp8_tc_n16_nw4_l2s_r8(
    GemvMultiArgs a,
    const uint8_t* __restrict__ x8,
    const float* __restrict__ x_sc,
    uint32_t m_rows
) {
    gemv_multi_fp8_tc_n16_nw4_r8_body<false>(a, x8, x_sc, m_rows, 0.0f);
}

extern "C" __global__ __launch_bounds__(128, 6) void smalltide_gemv_multi_fp8_tc_n16_nw4_relu2_l2s_r8(
    GemvMultiArgs a,
    const uint8_t* __restrict__ x8,
    const float* __restrict__ x_sc,
    uint32_t m_rows,
    float clamp_scale
) {
    gemv_multi_fp8_tc_n16_nw4_r8_body<true>(a, x8, x_sc, m_rows, clamp_scale);
}

extern "C" __global__ __launch_bounds__(128, 4) void smalltide_gemv_multi_fp8_tc_n16_nw4_l2s_r16(
    GemvMultiArgs a,
    const uint8_t* __restrict__ x8,
    const float* __restrict__ x_sc,
    uint32_t m_rows
) {
    gemv_multi_fp8_tc_n16_nw4_r16_body<false>(a, x8, x_sc, m_rows, 0.0f);
}

extern "C" __global__ __launch_bounds__(128, 4) void smalltide_gemv_multi_fp8_tc_n16_nw4_relu2_l2s_r16(
    GemvMultiArgs a,
    const uint8_t* __restrict__ x8,
    const float* __restrict__ x_sc,
    uint32_t m_rows,
    float clamp_scale
) {
    gemv_multi_fp8_tc_n16_nw4_r16_body<true>(a, x8, x_sc, m_rows, clamp_scale);
}

// 17 <= m_rows <= 32 Zero-Shuffle Native FP8 `m16n8k32` Split-K
extern "C" __global__ __launch_bounds__(256, 2) void smalltide_gemv_multi_fp8_tc_n16_sk_l2s_r32(
    GemvMultiArgs a,
    const uint8_t* __restrict__ x8,
    const float* __restrict__ x_sc,
    uint32_t m_rows
) {
#if __CUDA_ARCH__ >= 890
    uint32_t warp = threadIdx.x >> 5, l = threadIdx.x & 31u;
    uint32_t g = l >> 2, t4 = l & 3u;
    uint32_t kw = blockDim.x >> 5;
    uint32_t n0 = blockIdx.x * 16u;
    if (n0 >= a.total_rows) return;
    uint32_t si = 0u;
    #pragma unroll
    for (uint32_t i = 1u; i < 8u; ++i) {
        if (i < a.n_seg && n0 >= a.seg[i].row_start) si = i;
    }
    const GemvSeg sg = a.seg[si];
    uint32_t n_local = n0 - sg.row_start;
    uint32_t nl = n_local + g, nh = nl + 8u;
    bool blo = nl < sg.n_rows, bhi = nh < sg.n_rows;
    const uint8_t* wlo = reinterpret_cast<const uint8_t*>(sg.w) + static_cast<size_t>(blo ? nl : 0u) * sg.k_cols;
    const uint8_t* whi = reinterpret_cast<const uint8_t*>(sg.w) + static_cast<size_t>(bhi ? nh : 0u) * sg.k_cols;

    float acc[4][4];
    #pragma unroll
    for (uint32_t rg = 0u; rg < 4u; ++rg) {
        acc[rg][0] = 0.0f; acc[rg][1] = 0.0f; acc[rg][2] = 0.0f; acc[rg][3] = 0.0f;
    }
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    uint32_t k_step = kw * 128u;
    uint32_t k0 = warp * 128u;
    if (k0 < sg.k_cols) {
        uint4 wla = zero4, wlb = zero4, wha = zero4, whb = zero4;
        if (blo) st_ld_nc_efl2_256b_256(wlo + k0 + t4 * 32u, wla, wlb);
        if (bhi) st_ld_nc_efl2_256b_256(whi + k0 + t4 * 32u, wha, whb);
        st_pdl_wait();
        for (uint32_t k = k0; k < sg.k_cols; k += k_step) {
            uint32_t k1 = k + k_step;
            uint4 nwla = zero4, nwlb = zero4, nwha = zero4, nwhb = zero4;
            if (k1 < sg.k_cols) {
                if (blo) st_ld_nc_efl2_256b_256(wlo + k1 + t4 * 32u, nwla, nwlb);
                if (bhi) st_ld_nc_efl2_256b_256(whi + k1 + t4 * 32u, nwha, nwhb);
            }
            uint32_t kb = k + t4 * 32u;
            #pragma unroll
            for (uint32_t rg = 0u; rg < 4u; ++rg) {
                uint32_t row = rg * 8u + g;
                bool ok = row < m_rows;
                const uint8_t* xr = x8 + static_cast<size_t>(ok ? row : 0u) * sg.k_cols + kb;
                uint4 xa = ok ? __ldg(reinterpret_cast<const uint4*>(xr)) : zero4;
                uint4 xb = ok ? __ldg(reinterpret_cast<const uint4*>(xr + 16u)) : zero4;
                w4a_mma_m16n8k32_e4m3(acc[rg][0], acc[rg][1], acc[rg][2], acc[rg][3], wla.x, wha.x, wla.y, wha.y, xa.x, xa.y);
                w4a_mma_m16n8k32_e4m3(acc[rg][0], acc[rg][1], acc[rg][2], acc[rg][3], wla.z, wha.z, wla.w, wha.w, xa.z, xa.w);
                w4a_mma_m16n8k32_e4m3(acc[rg][0], acc[rg][1], acc[rg][2], acc[rg][3], wlb.x, whb.x, wlb.y, whb.y, xb.x, xb.y);
                w4a_mma_m16n8k32_e4m3(acc[rg][0], acc[rg][1], acc[rg][2], acc[rg][3], wlb.z, whb.z, wlb.w, whb.w, xb.z, xb.w);
            }
            wla = nwla; wlb = nwlb; wha = nwha; whb = nwhb;
        }
    } else {
        st_pdl_wait();
    }

    __shared__ float4 s_red[8][32];
    float sc_lo = blo ? (sg.scale ? __ldg(sg.scale + nl) : 1.0f) : 0.0f;
    float sc_hi = bhi ? (sg.scale ? __ldg(sg.scale + nh) : 1.0f) : 0.0f;
    #pragma unroll
    for (uint32_t rg = 0u; rg < 4u; ++rg) {
        if (kw > 1u) {
            s_red[warp][l] = make_float4(acc[rg][0], acc[rg][1], acc[rg][2], acc[rg][3]);
            __syncthreads();
            if (warp == 0u) {
                for (uint32_t w_i = 1u; w_i < kw; ++w_i) {
                    float4 v = s_red[w_i][l];
                    acc[rg][0] += v.x; acc[rg][1] += v.y; acc[rg][2] += v.z; acc[rg][3] += v.w;
                }
            }
            __syncthreads();
        }
        if (warp == 0u) {
            uint32_t r0 = rg * 8u + t4 * 2u, r1 = r0 + 1u;
            if (r0 < m_rows) {
                float xs = __ldg(x_sc + r0);
                float* yr = sg.y + static_cast<size_t>(r0) * sg.n_rows;
                if (blo) yr[nl] = acc[rg][0] * (sc_lo * xs);
                if (bhi) yr[nh] = acc[rg][2] * (sc_hi * xs);
            }
            if (r1 < m_rows) {
                float xs = __ldg(x_sc + r1);
                float* yr = sg.y + static_cast<size_t>(r1) * sg.n_rows;
                if (blo) yr[nl] = acc[rg][1] * (sc_lo * xs);
                if (bhi) yr[nh] = acc[rg][3] * (sc_hi * xs);
            }
        }
    }
#else
    (void)a; (void)x8; (void)x_sc; (void)m_rows;
#endif
}

// Wave 6A.2: Split-K transposed N=16 FP8 decode WMMA for 17 <= m_rows <= 32.
// Reuses EACH 256-bit EFL2 (or 128-bit __ldg) weight load and FP8 decode across ALL 4 row-groups
// (0..7, 8..15, 16..23, 24..31), eliminating the gemv_multi_wmma_m32 cliff at R=17..32!
// Grid: (ceil(total_rows / 16), 1, 1), Block: kw * 32 (kw in 1..=8).
template <bool L2_STREAM>
__device__ __forceinline__ void gemv_multi_wmma_n16_sk_r32_body(GemvMultiArgs a, uint32_t m_rows) {
    uint32_t warp = threadIdx.x >> 5, l = threadIdx.x & 31u;
    uint32_t g = l >> 2, tid = l & 3u;
    uint32_t kw = blockDim.x >> 5;
    uint32_t n0 = blockIdx.x * 16u;
    if (n0 >= a.total_rows) return;
    uint32_t si = 0u;
    #pragma unroll
    for (uint32_t i = 1u; i < 8u; ++i) {
        if (i < a.n_seg && n0 >= a.seg[i].row_start) si = i;
    }
    const GemvSeg sg = a.seg[si];
    uint32_t n_local = n0 - sg.row_start;
    uint32_t nl = n_local + g;
    uint32_t nh = nl + 8u;
    bool blo = nl < sg.n_rows;
    bool bhi = nh < sg.n_rows;
    const uint8_t* wlo = reinterpret_cast<const uint8_t*>(sg.w) + static_cast<size_t>(blo ? nl : 0u) * sg.k_cols;
    const uint8_t* whi = reinterpret_cast<const uint8_t*>(sg.w) + static_cast<size_t>(bhi ? nh : 0u) * sg.k_cols;

    bool ok[4];
    const float* xr[4];
    float acc[4][4];
    #pragma unroll
    for (uint32_t rg = 0u; rg < 4u; ++rg) {
        uint32_t row = rg * 8u + g;
        ok[rg] = row < m_rows;
        xr[rg] = sg.x + static_cast<size_t>(ok[rg] ? row : 0u) * sg.k_cols;
        acc[rg][0] = 0.0f; acc[rg][1] = 0.0f; acc[rg][2] = 0.0f; acc[rg][3] = 0.0f;
    }

    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const bool use_256 = L2_STREAM && ((sg.k_cols & 127u) == 0u) && ((reinterpret_cast<uintptr_t>(sg.w) & 31u) == 0u);

    auto mma_4g_u4 = [&](const uint4& wl, const uint4& wh, uint32_t k_off) {
        uint32_t wlw[4] = {wl.x, wl.y, wl.z, wl.w};
        uint32_t whw[4] = {wh.x, wh.y, wh.z, wh.w};
        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            uint32_t a0 = decode_fp8x2_half2_bits(static_cast<uint16_t>(wlw[s] & 0xFFFFu));
            uint32_t a1 = decode_fp8x2_half2_bits(static_cast<uint16_t>(whw[s] & 0xFFFFu));
            uint32_t a2 = decode_fp8x2_half2_bits(static_cast<uint16_t>(wlw[s] >> 16));
            uint32_t a3 = decode_fp8x2_half2_bits(static_cast<uint16_t>(whw[s] >> 16));
            uint32_t off4 = k_off + s * 4u;
            #pragma unroll
            for (uint32_t rg = 0u; rg < 4u; ++rg) {
                float4 xv = ok[rg] ? __ldg(reinterpret_cast<const float4*>(xr[rg] + off4)) : make_float4(0, 0, 0, 0);
                st_mma_m16n8k16_f16(acc[rg][0], acc[rg][1], acc[rg][2], acc[rg][3], a0, a1, a2, a3,
                    pack_f16x2_rn(xv.x, xv.y), pack_f16x2_rn(xv.z, xv.w),
                    acc[rg][0], acc[rg][1], acc[rg][2], acc[rg][3]);
            }
        }
    };

    if (use_256) {
        uint32_t k_step = kw * 128u;
        uint32_t k0 = warp * 128u;
        if (k0 < sg.k_cols) {
            uint4 wl0a = zero4, wl0b = zero4, wh0a = zero4, wh0b = zero4;
            if (blo) st_ld_nc_efl2_256b_256(wlo + k0 + tid * 32u, wl0a, wl0b);
            if (bhi) st_ld_nc_efl2_256b_256(whi + k0 + tid * 32u, wh0a, wh0b);
            st_pdl_wait();
            for (uint32_t k = k0; k < sg.k_cols; k += k_step) {
                uint32_t k1 = k + k_step;
                uint4 wl1a = zero4, wl1b = zero4, wh1a = zero4, wh1b = zero4;
                if (k1 < sg.k_cols) {
                    if (blo) st_ld_nc_efl2_256b_256(wlo + k1 + tid * 32u, wl1a, wl1b);
                    if (bhi) st_ld_nc_efl2_256b_256(whi + k1 + tid * 32u, wh1a, wh1b);
                }
                uint32_t kb = k + tid * 32u;
                mma_4g_u4(wl0a, wh0a, kb);
                mma_4g_u4(wl0b, wh0b, kb + 16u);
                wl0a = wl1a; wl0b = wl1b;
                wh0a = wh1a; wh0b = wh1b;
            }
        } else {
            st_pdl_wait();
        }
    } else {
        uint32_t k_step = kw * 64u;
        uint32_t k0 = warp * 64u;
        if (k0 < sg.k_cols) {
            uint4 wl0 = blo ? (L2_STREAM ? st_ld_l2_evict_u4(reinterpret_cast<const uint4*>(wlo + k0 + tid * 16u)) : __ldg(reinterpret_cast<const uint4*>(wlo + k0 + tid * 16u))) : zero4;
            uint4 wh0 = bhi ? (L2_STREAM ? st_ld_l2_evict_u4(reinterpret_cast<const uint4*>(whi + k0 + tid * 16u)) : __ldg(reinterpret_cast<const uint4*>(whi + k0 + tid * 16u))) : zero4;
            st_pdl_wait();
            for (uint32_t k = k0; k < sg.k_cols; k += k_step) {
                uint32_t k1 = k + k_step;
                uint4 wl1 = zero4, wh1 = zero4;
                if (k1 < sg.k_cols) {
                    wl1 = blo ? (L2_STREAM ? st_ld_l2_evict_u4(reinterpret_cast<const uint4*>(wlo + k1 + tid * 16u)) : __ldg(reinterpret_cast<const uint4*>(wlo + k1 + tid * 16u))) : zero4;
                    wh1 = bhi ? (L2_STREAM ? st_ld_l2_evict_u4(reinterpret_cast<const uint4*>(whi + k1 + tid * 16u)) : __ldg(reinterpret_cast<const uint4*>(whi + k1 + tid * 16u))) : zero4;
                }
                mma_4g_u4(wl0, wh0, k + tid * 16u);
                wl0 = wl1; wh0 = wh1;
            }
        } else {
            st_pdl_wait();
        }
    }

    if (kw > 1u) {
        __shared__ float4 s_red[8][32];
        #pragma unroll
        for (uint32_t rg = 0u; rg < 4u; ++rg) {
            if (warp > 0u) s_red[warp][l] = make_float4(acc[rg][0], acc[rg][1], acc[rg][2], acc[rg][3]);
            __syncthreads();
            if (warp == 0u) {
                for (uint32_t w = 1u; w < kw; ++w) {
                    float4 r = s_red[w][l];
                    acc[rg][0] += r.x; acc[rg][1] += r.y; acc[rg][2] += r.z; acc[rg][3] += r.w;
                }
            }
            if (rg < 3u) __syncthreads();
        }
        if (warp != 0u) return;
    }

    float sc_lo = (blo && sg.scale) ? __ldg(sg.scale + nl) : 1.0f;
    float sc_hi = (bhi && sg.scale) ? __ldg(sg.scale + nh) : 1.0f;
    uint32_t r0 = tid * 2u;
    uint32_t r1 = r0 + 1u;
    #pragma unroll
    for (uint32_t rg = 0u; rg < 4u; ++rg) {
        uint32_t rr0 = rg * 8u + r0;
        uint32_t rr1 = rg * 8u + r1;
        if (rr0 < m_rows) {
            float* yr = sg.y + static_cast<size_t>(rr0) * sg.n_rows;
            if (blo) yr[nl] = acc[rg][0] * sc_lo;
            if (bhi) yr[nh] = acc[rg][2] * sc_hi;
        }
        if (rr1 < m_rows) {
            float* yr = sg.y + static_cast<size_t>(rr1) * sg.n_rows;
            if (blo) yr[nl] = acc[rg][1] * sc_lo;
            if (bhi) yr[nh] = acc[rg][3] * sc_hi;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_gemv_multi_wmma_n16_sk_r32(GemvMultiArgs a, uint32_t m_rows) {
    gemv_multi_wmma_n16_sk_r32_body<false>(a, m_rows);
}
extern "C" __global__ __launch_bounds__(256, 2) void smalltide_gemv_multi_wmma_n16_sk_l2s_r32(GemvMultiArgs a, uint32_t m_rows) {
    gemv_multi_wmma_n16_sk_r32_body<true>(a, m_rows);
}
// ===========================================================================
// Wave 7B.2b: Native FP8 E4M3 mma.m16n8k32 verify kernel (R = 12..48, STACK:0!)
// Zero Split-K barriers, zero SMEM, 1-ahead st_ld_efl2_256 weight streaming,
// 1 byte/elem pre-quantized activations x8 (f32_to_fp8_rows).
// Grid: (total_rows / 32, 1, 1), Block: 128 (4 warps x 8 cols/warp = 32 cols/CTA).
// ===========================================================================
__device__ __forceinline__ void st_mma_m16n8k32_e4m3(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(c0), "=f"(c1), "=f"(c2), "=f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
#else
    (void)c0; (void)c1; (void)c2; (void)c3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

template <uint32_t NT_M>
__device__ __forceinline__ void gemm_fp8_e4m3_verify_multi_body(
    GemvMultiArgs a,
    const uint8_t* __restrict__ x8,
    const float* __restrict__ x_scales,
    uint32_t m_rows,
    uint32_t k_cols
) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g = lane >> 2;  // 0..7
    const uint32_t t = lane & 3u;  // 0..3

    const uint32_t n0_cta = blockIdx.x * 32u + warp * 8u;
    if (n0_cta >= a.total_rows) return;

    // Locate segment owning n0_cta (all segments have n_rows % 8 == 0).
    uint32_t base = 0u;
    uint32_t seg_idx = 0u;
    while (seg_idx + 1u < a.n_seg && n0_cta >= base + a.seg[seg_idx].n_rows) {
        base += a.seg[seg_idx].n_rows;
        ++seg_idx;
    }
    const GemvSeg sg = a.seg[seg_idx];
    const uint32_t local_n0 = n0_cta - base;
    if (local_n0 >= sg.n_rows) return;
    const uint32_t nr = local_n0 + g;
    const bool ok_w = (nr < sg.n_rows);
    const uint8_t* w_row = reinterpret_cast<const uint8_t*>(sg.w) + static_cast<size_t>(ok_w ? nr : 0u) * k_cols;

    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    float c[NT_M][4];
    #pragma unroll
    for (uint32_t mt = 0u; mt < NT_M; ++mt) {
        c[mt][0] = 0.0f; c[mt][1] = 0.0f; c[mt][2] = 0.0f; c[mt][3] = 0.0f;
    }

    // 1-ahead pipelined 32B EFL2 loads: each lane t covers K=[k + t*32 .. k + t*32 + 31] (2 uint4 = 4 MMAs).
    // Compute row pointers inside loop to keep peak regs low (STACK:0, LOCAL:0, 4 CTAs/SM!).
    uint4 wa0 = z4, wb0 = z4;
    if (ok_w) st_ld_nc_efl2_256b_256(w_row + t * 32u, wa0, wb0);

    #pragma unroll 1
    for (uint32_t k = 0u; k < k_cols; k += 128u) {
        uint4 wa1 = z4, wb1 = z4;
        if (ok_w && k + 128u < k_cols) {
            st_ld_nc_efl2_256b_256(w_row + k + 128u + t * 32u, wa1, wb1);
        }
        const uint32_t koff = k + t * 32u;
        #pragma unroll
        for (uint32_t mt = 0u; mt < NT_M; ++mt) {
            uint32_t ra = mt * 16u + g;
            uint32_t rb = ra + 8u;
            bool oka_m = (ra < m_rows);
            bool okb_m = (rb < m_rows);
            const uint8_t* xra = x8 + static_cast<size_t>(ra) * k_cols + koff;
            const uint8_t* xrb = x8 + static_cast<size_t>(rb) * k_cols + koff;
            uint4 xa = oka_m ? __ldg(reinterpret_cast<const uint4*>(xra)) : z4;
            uint4 xb = okb_m ? __ldg(reinterpret_cast<const uint4*>(xrb)) : z4;
            st_mma_m16n8k32_e4m3(c[mt][0], c[mt][1], c[mt][2], c[mt][3],
                xa.x, xb.x, xa.y, xb.y, wa0.x, wa0.y);
            st_mma_m16n8k32_e4m3(c[mt][0], c[mt][1], c[mt][2], c[mt][3],
                xa.z, xb.z, xa.w, xb.w, wa0.z, wa0.w);
            xa = oka_m ? __ldg(reinterpret_cast<const uint4*>(xra + 16u)) : z4;
            xb = okb_m ? __ldg(reinterpret_cast<const uint4*>(xrb + 16u)) : z4;
            st_mma_m16n8k32_e4m3(c[mt][0], c[mt][1], c[mt][2], c[mt][3],
                xa.x, xb.x, xa.y, xb.y, wb0.x, wb0.y);
            st_mma_m16n8k32_e4m3(c[mt][0], c[mt][1], c[mt][2], c[mt][3],
                xa.z, xb.z, xa.w, xb.w, wb0.z, wb0.w);
        }
        wa0 = wa1;
        wb0 = wb1;
    }

    const uint32_t c0 = local_n0 + t * 2u;
    const uint32_t c1 = c0 + 1u;
    const float ws0 = (c0 < sg.n_rows) ? (sg.scale ? __ldg(sg.scale + c0) : 1.0f) : 0.0f;
    const float ws1 = (c1 < sg.n_rows) ? (sg.scale ? __ldg(sg.scale + c1) : 1.0f) : 0.0f;
    #pragma unroll
    for (uint32_t mt = 0u; mt < NT_M; ++mt) {
        uint32_t ra = mt * 16u + g;
        uint32_t rb = ra + 8u;
        if (ra < m_rows) {
            float xs = __ldg(x_scales + ra);
            float* yr = sg.y + static_cast<size_t>(ra) * sg.n_rows;
            if (c0 < sg.n_rows) yr[c0] = c[mt][0] * (xs * ws0);
            if (c1 < sg.n_rows) yr[c1] = c[mt][1] * (xs * ws1);
        }
        if (rb < m_rows) {
            float xs = __ldg(x_scales + rb);
            float* yr = sg.y + static_cast<size_t>(rb) * sg.n_rows;
            if (c0 < sg.n_rows) yr[c0] = c[mt][2] * (xs * ws0);
            if (c1 < sg.n_rows) yr[c1] = c[mt][3] * (xs * ws1);
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void smalltide_gemm_fp8_e4m3_verify_m16(
    GemvMultiArgs a, const uint8_t* __restrict__ x8, const float* __restrict__ x_scales, uint32_t m_rows, uint32_t k_cols
) { gemm_fp8_e4m3_verify_multi_body<1u>(a, x8, x_scales, m_rows, k_cols); }

extern "C" __global__ __launch_bounds__(128, 4) void smalltide_gemm_fp8_e4m3_verify_m32(
    GemvMultiArgs a, const uint8_t* __restrict__ x8, const float* __restrict__ x_scales, uint32_t m_rows, uint32_t k_cols
) { gemm_fp8_e4m3_verify_multi_body<2u>(a, x8, x_scales, m_rows, k_cols); }

extern "C" __global__ __launch_bounds__(128, 4) void smalltide_gemm_fp8_e4m3_verify_m48(
    GemvMultiArgs a, const uint8_t* __restrict__ x8, const float* __restrict__ x_scales, uint32_t m_rows, uint32_t k_cols
) { gemm_fp8_e4m3_verify_multi_body<3u>(a, x8, x_scales, m_rows, k_cols); }

// Wave 12A.2: 4-warp split-K native FP8 E4M3 verify kernel for small-N shapes (e.g. HC Down N=256/272, K=8192).
template <uint32_t NT_M>
__device__ __forceinline__ void gemm_fp8_e4m3_verify_n8_multi_body(
    GemvMultiArgs a,
    const uint8_t* __restrict__ x8,
    const float* __restrict__ x_scales,
    uint32_t m_rows,
    uint32_t k_cols
) {
    uint32_t n0_global = blockIdx.x * 8u;
    if (n0_global >= a.total_rows) return;
    uint32_t base = 0u;
    uint32_t seg_idx = 0u;
    while (seg_idx + 1u < a.n_seg && n0_global >= base + a.seg[seg_idx].n_rows) {
        base += a.seg[seg_idx].n_rows;
        ++seg_idx;
    }
    const GemvSeg sg = a.seg[seg_idx];
    uint32_t local_n0 = n0_global - base;
    if (local_n0 >= sg.n_rows) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    const uint32_t w_row_idx = local_n0 + g;
    const bool ok_w = (w_row_idx < sg.n_rows);
    const uint8_t* w_row = reinterpret_cast<const uint8_t*>(sg.w) + static_cast<size_t>(ok_w ? w_row_idx : 0u) * k_cols;

    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    float c[NT_M][4];
    #pragma unroll
    for (uint32_t mt = 0u; mt < NT_M; ++mt) {
        c[mt][0] = c[mt][1] = c[mt][2] = c[mt][3] = 0.0f;
    }

    uint32_t k0 = wid * 128u;
    uint4 wa0 = z4, wb0 = z4;
    if (ok_w && k0 < k_cols) st_ld_nc_efl2_256b_256(w_row + k0 + t * 32u, wa0, wb0);

    #pragma unroll 1
    for (uint32_t k = k0; k < k_cols; k += 512u) {
        uint4 wa1 = z4, wb1 = z4;
        uint32_t kn = k + 512u;
        if (ok_w && kn < k_cols) st_ld_nc_efl2_256b_256(w_row + kn + t * 32u, wa1, wb1);
        const uint32_t koff = k + t * 32u;
        #pragma unroll
        for (uint32_t mt = 0u; mt < NT_M; ++mt) {
            uint32_t ra = mt * 16u + g;
            uint32_t rb = ra + 8u;
            bool oka_m = (ra < m_rows);
            bool okb_m = (rb < m_rows);
            const uint8_t* xra = x8 + static_cast<size_t>(ra) * k_cols + koff;
            const uint8_t* xrb = x8 + static_cast<size_t>(rb) * k_cols + koff;
            uint4 xa = oka_m ? __ldg(reinterpret_cast<const uint4*>(xra)) : z4;
            uint4 xb = okb_m ? __ldg(reinterpret_cast<const uint4*>(xrb)) : z4;
            st_mma_m16n8k32_e4m3(c[mt][0], c[mt][1], c[mt][2], c[mt][3], xa.x, xb.x, xa.y, xb.y, wa0.x, wa0.y);
            st_mma_m16n8k32_e4m3(c[mt][0], c[mt][1], c[mt][2], c[mt][3], xa.z, xb.z, xa.w, xb.w, wa0.z, wa0.w);
            xa = oka_m ? __ldg(reinterpret_cast<const uint4*>(xra + 16u)) : z4;
            xb = okb_m ? __ldg(reinterpret_cast<const uint4*>(xrb + 16u)) : z4;
            st_mma_m16n8k32_e4m3(c[mt][0], c[mt][1], c[mt][2], c[mt][3], xa.x, xb.x, xa.y, xb.y, wb0.x, wb0.y);
            st_mma_m16n8k32_e4m3(c[mt][0], c[mt][1], c[mt][2], c[mt][3], xa.z, xb.z, xa.w, xb.w, wb0.z, wb0.w);
        }
        wa0 = wa1;
        wb0 = wb1;
    }

    __shared__ float s_red[4][NT_M][32][4];
    #pragma unroll
    for (uint32_t mt = 0u; mt < NT_M; ++mt) {
        s_red[wid][mt][lane][0] = c[mt][0];
        s_red[wid][mt][lane][1] = c[mt][1];
        s_red[wid][mt][lane][2] = c[mt][2];
        s_red[wid][mt][lane][3] = c[mt][3];
    }
    __syncthreads();
    if (wid != 0u) return;

    const uint32_t c0 = local_n0 + t * 2u;
    const uint32_t c1 = c0 + 1u;
    const float ws0 = (c0 < sg.n_rows) ? (sg.scale ? __ldg(sg.scale + c0) : 1.0f) : 0.0f;
    const float ws1 = (c1 < sg.n_rows) ? (sg.scale ? __ldg(sg.scale + c1) : 1.0f) : 0.0f;
    #pragma unroll
    for (uint32_t mt = 0u; mt < NT_M; ++mt) {
        float d0 = s_red[0][mt][lane][0] + s_red[1][mt][lane][0] + s_red[2][mt][lane][0] + s_red[3][mt][lane][0];
        float d1 = s_red[0][mt][lane][1] + s_red[1][mt][lane][1] + s_red[2][mt][lane][1] + s_red[3][mt][lane][1];
        float d2 = s_red[0][mt][lane][2] + s_red[1][mt][lane][2] + s_red[2][mt][lane][2] + s_red[3][mt][lane][2];
        float d3 = s_red[0][mt][lane][3] + s_red[1][mt][lane][3] + s_red[2][mt][lane][3] + s_red[3][mt][lane][3];
        uint32_t ra = mt * 16u + g;
        uint32_t rb = ra + 8u;
        if (ra < m_rows) {
            float xs = __ldg(x_scales + ra);
            float* yr = sg.y + static_cast<size_t>(ra) * sg.n_rows;
            if (c0 < sg.n_rows) yr[c0] = d0 * (xs * ws0);
            if (c1 < sg.n_rows) yr[c1] = d1 * (xs * ws1);
        }
        if (rb < m_rows) {
            float xs = __ldg(x_scales + rb);
            float* yr = sg.y + static_cast<size_t>(rb) * sg.n_rows;
            if (c0 < sg.n_rows) yr[c0] = d2 * (xs * ws0);
            if (c1 < sg.n_rows) yr[c1] = d3 * (xs * ws1);
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void smalltide_gemm_fp8_e4m3_verify_n8_m16(
    GemvMultiArgs a, const uint8_t* __restrict__ x8, const float* __restrict__ x_scales, uint32_t m_rows, uint32_t k_cols
) { gemm_fp8_e4m3_verify_n8_multi_body<1u>(a, x8, x_scales, m_rows, k_cols); }

extern "C" __global__ __launch_bounds__(128, 4) void smalltide_gemm_fp8_e4m3_verify_n8_m32(
    GemvMultiArgs a, const uint8_t* __restrict__ x8, const float* __restrict__ x_scales, uint32_t m_rows, uint32_t k_cols
) { gemm_fp8_e4m3_verify_n8_multi_body<2u>(a, x8, x_scales, m_rows, k_cols); }

extern "C" __global__ __launch_bounds__(128, 4) void smalltide_gemm_fp8_e4m3_verify_n8_m48(
    GemvMultiArgs a, const uint8_t* __restrict__ x8, const float* __restrict__ x_scales, uint32_t m_rows, uint32_t k_cols
) { gemm_fp8_e4m3_verify_n8_multi_body<3u>(a, x8, x_scales, m_rows, k_cols); }

// Wave 22A: 8-warp split-K native FP8 E4M3 verify kernels (up to 230.4 GB/s on GB10!).
template <uint32_t NT_M, uint32_t N_ROWS, uint32_t KW, bool HALF_LAST = false, bool CLAMPED_RELU2 = false>
__device__ __forceinline__ void gemm_fp8_e4m3_verify_sk_multi_body(
    GemvMultiArgs a, const uint8_t* __restrict__ x8, const float* __restrict__ x_scales, uint32_t m_rows, uint32_t k_cols, float clamp_scale = 0.0f
) {
    uint32_t n0_global = blockIdx.x * N_ROWS;
    if (n0_global >= a.total_rows) return;
    uint32_t base = 0u, seg_idx = 0u;
    while (seg_idx + 1u < a.n_seg && n0_global >= base + a.seg[seg_idx].n_rows) { base += a.seg[seg_idx].n_rows; ++seg_idx; }
    const GemvSeg sg = a.seg[seg_idx];
    uint32_t local_n0 = n0_global - base;
    if (local_n0 >= sg.n_rows) return;

    const uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    const uint32_t w_row_idx = local_n0 + (N_ROWS == 4u ? (g & 3u) : g);
    const bool ok_w = (N_ROWS == 4u ? (g < 4u) : true) && (w_row_idx < sg.n_rows);
    const uint8_t* w_row = reinterpret_cast<const uint8_t*>(sg.w) + static_cast<size_t>(ok_w ? w_row_idx : 0u) * k_cols;

    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    float c[NT_M][4];
    #pragma unroll
    for (uint32_t mt = 0u; mt < NT_M; ++mt) c[mt][0] = c[mt][1] = c[mt][2] = c[mt][3] = 0.0f;

    constexpr uint32_t k_per = KW * 128u;
    uint32_t k0 = wid * 128u;
    uint4 wa0 = z4, wb0 = z4;
    if (ok_w && k0 < k_cols) st_ld_nc_efl2_256b_256(w_row + k0 + t * 32u, wa0, wb0);
    #pragma unroll 1
    for (uint32_t k = k0; k < k_cols; k += k_per) {
        uint4 wa1 = z4, wb1 = z4;
        if (ok_w && k + k_per < k_cols) st_ld_nc_efl2_256b_256(w_row + k + k_per + t * 32u, wa1, wb1);
        const uint32_t koff = k + t * 32u;
        #pragma unroll
        for (uint32_t mt = 0u; mt < NT_M; ++mt) {
            uint32_t ra = mt * 16u + g, rb = ra + 8u;
            const bool drop_b = HALF_LAST && (mt + 1u == NT_M);
            bool oka_m = (ra < m_rows), okb_m = !drop_b && (rb < m_rows);
            const uint8_t* xra = x8 + static_cast<size_t>(ra) * k_cols + koff;
            const uint8_t* xrb = x8 + static_cast<size_t>(rb) * k_cols + koff;
            uint4 xa = oka_m ? __ldg(reinterpret_cast<const uint4*>(xra)) : z4;
            uint4 xb = okb_m ? __ldg(reinterpret_cast<const uint4*>(xrb)) : z4;
            st_mma_m16n8k32_e4m3(c[mt][0], c[mt][1], c[mt][2], c[mt][3], xa.x, xb.x, xa.y, xb.y, wa0.x, wa0.y);
            st_mma_m16n8k32_e4m3(c[mt][0], c[mt][1], c[mt][2], c[mt][3], xa.z, xb.z, xa.w, xb.w, wa0.z, wa0.w);
            xa = oka_m ? __ldg(reinterpret_cast<const uint4*>(xra + 16u)) : z4;
            xb = okb_m ? __ldg(reinterpret_cast<const uint4*>(xrb + 16u)) : z4;
            st_mma_m16n8k32_e4m3(c[mt][0], c[mt][1], c[mt][2], c[mt][3], xa.x, xb.x, xa.y, xb.y, wb0.x, wb0.y);
            st_mma_m16n8k32_e4m3(c[mt][0], c[mt][1], c[mt][2], c[mt][3], xa.z, xb.z, xa.w, xb.w, wb0.z, wb0.w);
        }
        wa0 = wa1; wb0 = wb1;
    }

    __shared__ float s_red[KW][NT_M][32][4];
    #pragma unroll
    for (uint32_t mt = 0u; mt < NT_M; ++mt) {
        s_red[wid][mt][lane][0] = c[mt][0]; s_red[wid][mt][lane][1] = c[mt][1];
        s_red[wid][mt][lane][2] = c[mt][2]; s_red[wid][mt][lane][3] = c[mt][3];
    }
    __syncthreads();
    if (wid != 0u) return;
    if (N_ROWS == 4u && t >= 2u) return;

    const uint32_t c0 = local_n0 + t * 2u, c1 = c0 + 1u;
    const float ws0 = (c0 < sg.n_rows) ? (sg.scale ? __ldg(sg.scale + c0) : 1.0f) : 0.0f;
    const float ws1 = (c1 < sg.n_rows) ? (sg.scale ? __ldg(sg.scale + c1) : 1.0f) : 0.0f;
    #pragma unroll
    for (uint32_t mt = 0u; mt < NT_M; ++mt) {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < KW; ++w) {
            d0 += s_red[w][mt][lane][0]; d1 += s_red[w][mt][lane][1];
            d2 += s_red[w][mt][lane][2]; d3 += s_red[w][mt][lane][3];
        }
        uint32_t ra = mt * 16u + g, rb = ra + 8u;
        auto act = [&](float v) -> float {
            if constexpr (CLAMPED_RELU2) {
                float u = fminf(fmaxf(v, 0.0f), clamp_scale);
                return u * u;
            } else {
                return v;
            }
        };
        if (ra < m_rows) {
            float xs = __ldg(x_scales + ra);
            float* yr = sg.y + static_cast<size_t>(ra) * sg.n_rows;
            if (c0 < sg.n_rows) yr[c0] = act(d0 * (xs * ws0));
            if (c1 < sg.n_rows) yr[c1] = act(d1 * (xs * ws1));
        }
        if (rb < m_rows) {
            float xs = __ldg(x_scales + rb);
            float* yr = sg.y + static_cast<size_t>(rb) * sg.n_rows;
            if (c0 < sg.n_rows) yr[c0] = act(d2 * (xs * ws0));
            if (c1 < sg.n_rows) yr[c1] = act(d3 * (xs * ws1));
        }
    }
}

template <uint32_t N_ROWS, uint32_t KW>
__device__ __forceinline__ void gemm_fp8_e4m3_verify_b1_sk_multi_body(
    GemvMultiArgs a, const uint8_t* __restrict__ x8, const float* __restrict__ x_scales, uint32_t m_rows, uint32_t k_cols
) {
    uint32_t n0_global = blockIdx.x * N_ROWS;
    if (n0_global >= a.total_rows) return;
    uint32_t base = 0u, seg_idx = 0u;
    while (seg_idx + 1u < a.n_seg && n0_global >= base + a.seg[seg_idx].n_rows) { base += a.seg[seg_idx].n_rows; ++seg_idx; }
    const GemvSeg sg = a.seg[seg_idx];
    uint32_t local_n0 = n0_global - base;
    if (local_n0 >= sg.n_rows) return;

    const uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    const uint32_t w_row_idx = local_n0 + (N_ROWS == 4u ? (g & 3u) : g);
    const bool ok_w = (N_ROWS == 4u ? (g < 4u) : true) && (w_row_idx < sg.n_rows);
    const uint8_t* w_row = reinterpret_cast<const uint8_t*>(sg.w) + static_cast<size_t>(ok_w ? w_row_idx : 0u) * k_cols;

    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    const bool oka_m = (g < m_rows);
    const uint8_t* xra_base = x8 + static_cast<size_t>(oka_m ? g : 0u) * k_cols;

    constexpr uint32_t k_per = KW * 128u;
    uint32_t k0 = wid * 128u;
    uint4 wa0 = z4, wb0 = z4;
    if (ok_w && k0 < k_cols) st_ld_nc_efl2_256b_256(w_row + k0 + t * 32u, wa0, wb0);
    #pragma unroll 1
    for (uint32_t k = k0; k < k_cols; k += k_per) {
        uint4 wa1 = z4, wb1 = z4;
        if (ok_w && k + k_per < k_cols) st_ld_nc_efl2_256b_256(w_row + k + k_per + t * 32u, wa1, wb1);
        const uint32_t koff = k + t * 32u;
        uint4 xa = oka_m ? __ldg(reinterpret_cast<const uint4*>(xra_base + koff)) : z4;
        st_mma_m16n8k32_e4m3(c0, c1, c2, c3, xa.x, 0u, xa.y, 0u, wa0.x, wa0.y);
        st_mma_m16n8k32_e4m3(c0, c1, c2, c3, xa.z, 0u, xa.w, 0u, wa0.z, wa0.w);
        xa = oka_m ? __ldg(reinterpret_cast<const uint4*>(xra_base + koff + 16u)) : z4;
        st_mma_m16n8k32_e4m3(c0, c1, c2, c3, xa.x, 0u, xa.y, 0u, wb0.x, wb0.y);
        st_mma_m16n8k32_e4m3(c0, c1, c2, c3, xa.z, 0u, xa.w, 0u, wb0.z, wb0.w);
        wa0 = wa1; wb0 = wb1;
    }

    __shared__ float s_red[KW][32][2];
    s_red[wid][lane][0] = c0; s_red[wid][lane][1] = c1;
    __syncthreads();
    if (wid != 0u) return;
    if (N_ROWS == 4u && t >= 2u) return;

    const uint32_t col0 = local_n0 + t * 2u, col1 = col0 + 1u;
    const float ws0 = (col0 < sg.n_rows) ? (sg.scale ? __ldg(sg.scale + col0) : 1.0f) : 0.0f;
    const float ws1 = (col1 < sg.n_rows) ? (sg.scale ? __ldg(sg.scale + col1) : 1.0f) : 0.0f;
    float d0 = 0.0f, d1 = 0.0f;
    #pragma unroll
    for (uint32_t w = 0u; w < KW; ++w) { d0 += s_red[w][lane][0]; d1 += s_red[w][lane][1]; }
    if (oka_m) {
        float xs = __ldg(x_scales + g);
        float* yr = sg.y + static_cast<size_t>(g) * sg.n_rows;
        if (col0 < sg.n_rows) yr[col0] = d0 * (xs * ws0);
        if (col1 < sg.n_rows) yr[col1] = d1 * (xs * ws1);
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_gemm_fp8_e4m3_verify_n8_sk8_m16(
    GemvMultiArgs a, const uint8_t* __restrict__ x8, const float* __restrict__ x_scales, uint32_t m_rows, uint32_t k_cols
) { gemm_fp8_e4m3_verify_sk_multi_body<1u, 8u, 8u>(a, x8, x_scales, m_rows, k_cols); }

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_gemm_fp8_e4m3_verify_n8_sk8_m32(
    GemvMultiArgs a, const uint8_t* __restrict__ x8, const float* __restrict__ x_scales, uint32_t m_rows, uint32_t k_cols
) { gemm_fp8_e4m3_verify_sk_multi_body<2u, 8u, 8u>(a, x8, x_scales, m_rows, k_cols); }

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_gemm_fp8_e4m3_verify_n8_sk8_m16_relu2(
    GemvMultiArgs a, const uint8_t* __restrict__ x8, const float* __restrict__ x_scales, uint32_t m_rows, uint32_t k_cols, float clamp_scale
) { gemm_fp8_e4m3_verify_sk_multi_body<1u, 8u, 8u, false, true>(a, x8, x_scales, m_rows, k_cols, clamp_scale); }

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_gemm_fp8_e4m3_verify_n8_sk8_m32_relu2(
    GemvMultiArgs a, const uint8_t* __restrict__ x8, const float* __restrict__ x_scales, uint32_t m_rows, uint32_t k_cols, float clamp_scale
) { gemm_fp8_e4m3_verify_sk_multi_body<2u, 8u, 8u, false, true>(a, x8, x_scales, m_rows, k_cols, clamp_scale); }

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_gemm_fp8_e4m3_verify_n8_sk8_m40(
    GemvMultiArgs a, const uint8_t* __restrict__ x8, const float* __restrict__ x_scales, uint32_t m_rows, uint32_t k_cols
) { gemm_fp8_e4m3_verify_sk_multi_body<3u, 8u, 8u, true>(a, x8, x_scales, m_rows, k_cols); }

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_gemm_fp8_e4m3_verify_n8_sk8_m48(
    GemvMultiArgs a, const uint8_t* __restrict__ x8, const float* __restrict__ x_scales, uint32_t m_rows, uint32_t k_cols
) { gemm_fp8_e4m3_verify_sk_multi_body<3u, 8u, 8u>(a, x8, x_scales, m_rows, k_cols); }

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_gemm_fp8_e4m3_verify_n8_sk8_m64(
    GemvMultiArgs a, const uint8_t* __restrict__ x8, const float* __restrict__ x_scales, uint32_t m_rows, uint32_t k_cols
) { gemm_fp8_e4m3_verify_sk_multi_body<4u, 8u, 8u>(a, x8, x_scales, m_rows, k_cols); }

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_gemm_fp8_e4m3_verify_n4_sk8_m8(
    GemvMultiArgs a, const uint8_t* __restrict__ x8, const float* __restrict__ x_scales, uint32_t m_rows, uint32_t k_cols
) { gemm_fp8_e4m3_verify_b1_sk_multi_body<4u, 8u>(a, x8, x_scales, m_rows, k_cols); }

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_gemm_fp8_e4m3_verify_n8_sk8_m8(
    GemvMultiArgs a, const uint8_t* __restrict__ x8, const float* __restrict__ x_scales, uint32_t m_rows, uint32_t k_cols
) { gemm_fp8_e4m3_verify_b1_sk_multi_body<8u, 8u>(a, x8, x_scales, m_rows, k_cols); }


// Wave 12A.3: Fused `silu(g) * u -> FP8 E4M3` row quantizer for shared-expert / DFlash2 TC verify path.
extern "C" __global__ void smalltide_silu_mul_to_fp8_rows(
    uint8_t* __restrict__ x8,
    float* __restrict__ x_scales,
    const float* __restrict__ g_in,
    const float* __restrict__ u_in,
    uint32_t m_rows,
    uint32_t k_cols
) {
    const uint32_t r = blockIdx.x;
    if (r >= m_rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wid = tid >> 5;
    const uint32_t k4 = k_cols >> 2;
    const float4* g4 = reinterpret_cast<const float4*>(g_in + static_cast<size_t>(r) * k_cols);
    const float4* u4 = reinterpret_cast<const float4*>(u_in + static_cast<size_t>(r) * k_cols);
    uint32_t* dst4 = reinterpret_cast<uint32_t*>(x8 + static_cast<size_t>(r) * k_cols);
    auto silu_fn = [](float x) -> float { return x / (1.0f + expf(-x)); };

    float amax = 0.0f;
    for (uint32_t i = tid; i < k4; i += 256u) {
        float4 gv = __ldg(g4 + i);
        float4 uv = __ldg(u4 + i);
        float a = silu_fn(gv.x) * uv.x;
        float b = silu_fn(gv.y) * uv.y;
        float c = silu_fn(gv.z) * uv.z;
        float d = silu_fn(gv.w) * uv.w;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(c), fabsf(d))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    __shared__ float s_max[8];
    if (lane == 0u) s_max[wid] = amax;
    __syncthreads();
    if (wid == 0u) {
        float v = (lane < 8u) ? s_max[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
        if (lane == 0u) s_max[0] = v;
    }
    __syncthreads();

    float row_max = s_max[0];
    float scale = (row_max > 1e-12f) ? (row_max / 448.0f) : 1.0f;
    float inv = (row_max > 1e-12f) ? (448.0f / row_max) : 0.0f;
    if (tid == 0u) x_scales[r] = scale;

    for (uint32_t i = tid; i < k4; i += 256u) {
        float4 gv = __ldg(g4 + i);
        float4 uv = __ldg(u4 + i);
        float a0 = silu_fn(gv.x) * uv.x * inv;
        float a1 = silu_fn(gv.y) * uv.y * inv;
        float a2 = silu_fn(gv.z) * uv.z * inv;
        float a3 = silu_fn(gv.w) * uv.w * inv;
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

extern "C" __global__ __launch_bounds__(256, 4) void smalltide_gemv_multi_wmma_n16_sk_relu2(GemvMultiArgs a, uint32_t m_rows, float clamp_scale) {
    gemv_multi_wmma_n16_sk_body<true, false, false>(a, m_rows, clamp_scale);
}
extern "C" __global__ __launch_bounds__(256, 2) void smalltide_gemv_multi_wmma_n16_sk_relu2_r16(GemvMultiArgs a, uint32_t m_rows, float clamp_scale) {
    gemv_multi_wmma_n16_sk_body<true, false, true>(a, m_rows, clamp_scale);
}
extern "C" __global__ __launch_bounds__(256, 4) void smalltide_gemv_multi_wmma_n16_sk_relu2_l2s(GemvMultiArgs a, uint32_t m_rows, float clamp_scale) {
    gemv_multi_wmma_n16_sk_body<true, true, false>(a, m_rows, clamp_scale);
}
extern "C" __global__ __launch_bounds__(256, 2) void smalltide_gemv_multi_wmma_n16_sk_relu2_l2s_r16(GemvMultiArgs a, uint32_t m_rows, float clamp_scale) {
    gemv_multi_wmma_n16_sk_body<true, true, true>(a, m_rows, clamp_scale);
}

// Sparse-index-emitting variant of `n16_sk_relu2` (`1 <= m_rows <= 16`, single segment `a.seg[0]`):
// Emits active neuron indices (`max_r relu2(v) > sparse_eps`) directly from warp-0 registers into
// `nz_meta` (`nz_meta[0] = nnz`, `nz_meta[1 + i] = active_k`), zeroes `zero_y` for Split-K W2
// atomicAdd in parallel (~0.05 us), and resets `next_nz_meta[0] = 0` for ping-pong reuse.
// Supports 2-tier sparsity: `sparse_eps == 0.0f` (exact-zero lossless) or `> 0.0f` (near-zero).
extern "C" __global__ __launch_bounds__(256, 4) void smalltide_gemv_multi_wmma_n16_sk_relu2_idx(
    GemvMultiArgs a,
    uint32_t m_rows,
    float clamp_scale,
    uint32_t* __restrict__ nz_meta,
    uint32_t* __restrict__ next_nz_meta,
    float* __restrict__ zero_y,
    uint32_t zero_elems,
    float sparse_eps
) {
    uint32_t warp = threadIdx.x >> 5, l = threadIdx.x & 31u;
    uint32_t g = l >> 2, tid = l & 3u;
    uint32_t kw = blockDim.x >> 5;
    uint32_t n0 = blockIdx.x * 16u;
    if (n0 >= a.total_rows) return;
    const GemvSeg sg = a.seg[0];
    uint32_t nl = n0 + g;
    uint32_t nh = nl + 8u;
    bool blo = nl < sg.n_rows;
    bool bhi = nh < sg.n_rows;
    const uint8_t* wlo = reinterpret_cast<const uint8_t*>(sg.w) + static_cast<size_t>(blo ? nl : 0u) * sg.k_cols;
    const uint8_t* whi = reinterpret_cast<const uint8_t*>(sg.w) + static_cast<size_t>(bhi ? nh : 0u) * sg.k_cols;
    bool oka = g < m_rows;
    bool okb = (g + 8u) < m_rows;
    const float* xr0 = sg.x + static_cast<size_t>(oka ? g : 0u) * sg.k_cols;
    const float* xr1 = sg.x + static_cast<size_t>(okb ? (g + 8u) : 0u) * sg.k_cols;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    uint32_t k_step = kw * 64u;
    uint32_t k0 = warp * 64u;
    if (k0 < sg.k_cols) {
        uint4 wl0 = blo ? __ldg(reinterpret_cast<const uint4*>(wlo + k0 + tid * 16u)) : zero4;
        uint4 wh0 = bhi ? __ldg(reinterpret_cast<const uint4*>(whi + k0 + tid * 16u)) : zero4;
        uint32_t k1 = k0 + k_step;
        uint4 wl1 = (blo && k1 < sg.k_cols) ? __ldg(reinterpret_cast<const uint4*>(wlo + k1 + tid * 16u)) : zero4;
        uint4 wh1 = (bhi && k1 < sg.k_cols) ? __ldg(reinterpret_cast<const uint4*>(whi + k1 + tid * 16u)) : zero4;
        st_pdl_wait();
        if (next_nz_meta != nullptr && blockIdx.x == 0u && threadIdx.x == 0u) {
            next_nz_meta[0] = 0u;
        }
        if (zero_y != nullptr) {
            uint32_t z4 = zero_elems >> 2;
            uint32_t gtid = blockIdx.x * blockDim.x + threadIdx.x;
            uint32_t gstride = gridDim.x * blockDim.x;
            float4* zy4 = reinterpret_cast<float4*>(zero_y);
            for (uint32_t i = gtid; i < z4; i += gstride) {
                zy4[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        if (m_rows <= 8u) {
            for (uint32_t k = k0; k < sg.k_cols; k += k_step) {
                uint32_t k2 = k + 2u * k_step;
                uint4 wl2 = (blo && k2 < sg.k_cols) ? __ldg(reinterpret_cast<const uint4*>(wlo + k2 + tid * 16u)) : zero4;
                uint4 wh2 = (bhi && k2 < sg.k_cols) ? __ldg(reinterpret_cast<const uint4*>(whi + k2 + tid * 16u)) : zero4;
                const float4* xp = reinterpret_cast<const float4*>(xr0 + k + tid * 16u);
                float4 x0 = oka ? __ldg(xp + 0) : make_float4(0, 0, 0, 0);
                float4 x1 = oka ? __ldg(xp + 1) : make_float4(0, 0, 0, 0);
                float4 x2 = oka ? __ldg(xp + 2) : make_float4(0, 0, 0, 0);
                float4 x3 = oka ? __ldg(xp + 3) : make_float4(0, 0, 0, 0);

                st_mma_m16n8k16_f16(d0, d1, d2, d3,
                    decode_fp8x2_half2_bits(static_cast<uint16_t>(wl0.x & 0xFFFFu)),
                    decode_fp8x2_half2_bits(static_cast<uint16_t>(wh0.x & 0xFFFFu)),
                    decode_fp8x2_half2_bits(static_cast<uint16_t>(wl0.x >> 16)),
                    decode_fp8x2_half2_bits(static_cast<uint16_t>(wh0.x >> 16)),
                    pack_f16x2_rn(x0.x, x0.y), pack_f16x2_rn(x0.z, x0.w), d0, d1, d2, d3);
                st_mma_m16n8k16_f16(d0, d1, d2, d3,
                    decode_fp8x2_half2_bits(static_cast<uint16_t>(wl0.y & 0xFFFFu)),
                    decode_fp8x2_half2_bits(static_cast<uint16_t>(wh0.y & 0xFFFFu)),
                    decode_fp8x2_half2_bits(static_cast<uint16_t>(wl0.y >> 16)),
                    decode_fp8x2_half2_bits(static_cast<uint16_t>(wh0.y >> 16)),
                    pack_f16x2_rn(x1.x, x1.y), pack_f16x2_rn(x1.z, x1.w), d0, d1, d2, d3);
                st_mma_m16n8k16_f16(d0, d1, d2, d3,
                    decode_fp8x2_half2_bits(static_cast<uint16_t>(wl0.z & 0xFFFFu)),
                    decode_fp8x2_half2_bits(static_cast<uint16_t>(wh0.z & 0xFFFFu)),
                    decode_fp8x2_half2_bits(static_cast<uint16_t>(wl0.z >> 16)),
                    decode_fp8x2_half2_bits(static_cast<uint16_t>(wh0.z >> 16)),
                    pack_f16x2_rn(x2.x, x2.y), pack_f16x2_rn(x2.z, x2.w), d0, d1, d2, d3);
                st_mma_m16n8k16_f16(d0, d1, d2, d3,
                    decode_fp8x2_half2_bits(static_cast<uint16_t>(wl0.w & 0xFFFFu)),
                    decode_fp8x2_half2_bits(static_cast<uint16_t>(wh0.w & 0xFFFFu)),
                    decode_fp8x2_half2_bits(static_cast<uint16_t>(wl0.w >> 16)),
                    decode_fp8x2_half2_bits(static_cast<uint16_t>(wh0.w >> 16)),
                    pack_f16x2_rn(x3.x, x3.y), pack_f16x2_rn(x3.z, x3.w), d0, d1, d2, d3);

                wl0 = wl1; wh0 = wh1;
                wl1 = wl2; wh1 = wh2;
            }
        } else {
            for (uint32_t k = k0; k < sg.k_cols; k += k_step) {
                uint32_t k2 = k + 2u * k_step;
                uint4 wl2 = (blo && k2 < sg.k_cols) ? __ldg(reinterpret_cast<const uint4*>(wlo + k2 + tid * 16u)) : zero4;
                uint4 wh2 = (bhi && k2 < sg.k_cols) ? __ldg(reinterpret_cast<const uint4*>(whi + k2 + tid * 16u)) : zero4;
                const float4* xp0 = reinterpret_cast<const float4*>(xr0 + k + tid * 16u);
                const float4* xp1 = reinterpret_cast<const float4*>(xr1 + k + tid * 16u);
                uint32_t wlw[4] = {wl0.x, wl0.y, wl0.z, wl0.w};
                uint32_t whw[4] = {wh0.x, wh0.y, wh0.z, wh0.w};
                #pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    uint32_t a0 = decode_fp8x2_half2_bits(static_cast<uint16_t>(wlw[s] & 0xFFFFu));
                    uint32_t a1 = decode_fp8x2_half2_bits(static_cast<uint16_t>(whw[s] & 0xFFFFu));
                    uint32_t a2 = decode_fp8x2_half2_bits(static_cast<uint16_t>(wlw[s] >> 16));
                    uint32_t a3 = decode_fp8x2_half2_bits(static_cast<uint16_t>(whw[s] >> 16));
                    float4 xa = oka ? __ldg(xp0 + s) : make_float4(0, 0, 0, 0);
                    st_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3,
                        pack_f16x2_rn(xa.x, xa.y), pack_f16x2_rn(xa.z, xa.w), d0, d1, d2, d3);
                    float4 xb = okb ? __ldg(xp1 + s) : make_float4(0, 0, 0, 0);
                    st_mma_m16n8k16_f16(e0, e1, e2, e3, a0, a1, a2, a3,
                        pack_f16x2_rn(xb.x, xb.y), pack_f16x2_rn(xb.z, xb.w), e0, e1, e2, e3);
                }

                wl0 = wl1; wh0 = wh1;
                wl1 = wl2; wh1 = wh2;
            }
        }
    } else {
        st_pdl_wait();
    }
    if (kw > 1u) {
        __shared__ float4 s_red[8][32];
        if (m_rows <= 8u) {
            if (warp > 0u) s_red[warp][l] = make_float4(d0, d1, d2, d3);
            __syncthreads();
            if (warp != 0u) return;
            for (uint32_t w = 1u; w < kw; ++w) {
                float4 r = s_red[w][l];
                d0 += r.x; d1 += r.y; d2 += r.z; d3 += r.w;
            }
        } else {
            if (warp > 0u) s_red[warp][l] = make_float4(d0, d1, d2, d3);
            __syncthreads();
            if (warp == 0u) {
                for (uint32_t w = 1u; w < kw; ++w) {
                    float4 r = s_red[w][l];
                    d0 += r.x; d1 += r.y; d2 += r.z; d3 += r.w;
                }
            }
            __syncthreads();
            if (warp > 0u) s_red[warp][l] = make_float4(e0, e1, e2, e3);
            __syncthreads();
            if (warp != 0u) return;
            for (uint32_t w = 1u; w < kw; ++w) {
                float4 r = s_red[w][l];
                e0 += r.x; e1 += r.y; e2 += r.z; e3 += r.w;
            }
        }
    }
    uint32_t r0 = tid * 2u;
    uint32_t r1 = r0 + 1u;
    float sc_lo = (blo && sg.scale) ? __ldg(sg.scale + nl) : 1.0f;
    float sc_hi = (bhi && sg.scale) ? __ldg(sg.scale + nh) : 1.0f;
    auto apply = [&](float v) -> float {
        v = (v <= 0.0f) ? 0.0f : (clamp_scale * tanhf(v / clamp_scale));
        v *= v;
        return (v <= sparse_eps) ? 0.0f : v;
    };
    float v_d0 = (r0 < m_rows && blo) ? apply(d0 * sc_lo) : 0.0f;
    float v_d2 = (r0 < m_rows && bhi) ? apply(d2 * sc_hi) : 0.0f;
    float v_d1 = (r1 < m_rows && blo) ? apply(d1 * sc_lo) : 0.0f;
    float v_d3 = (r1 < m_rows && bhi) ? apply(d3 * sc_hi) : 0.0f;
    if (r0 < m_rows) {
        float* yr = sg.y + static_cast<size_t>(r0) * sg.n_rows;
        if (blo) yr[nl] = v_d0;
        if (bhi) yr[nh] = v_d2;
    }
    if (r1 < m_rows) {
        float* yr = sg.y + static_cast<size_t>(r1) * sg.n_rows;
        if (blo) yr[nl] = v_d1;
        if (bhi) yr[nh] = v_d3;
    }
    float v_e0 = 0.0f, v_e1 = 0.0f, v_e2 = 0.0f, v_e3 = 0.0f;
    if (m_rows > 8u) {
        uint32_t r2 = r0 + 8u;
        uint32_t r3 = r1 + 8u;
        v_e0 = (r2 < m_rows && blo) ? apply(e0 * sc_lo) : 0.0f;
        v_e2 = (r2 < m_rows && bhi) ? apply(e2 * sc_hi) : 0.0f;
        v_e1 = (r3 < m_rows && blo) ? apply(e1 * sc_lo) : 0.0f;
        v_e3 = (r3 < m_rows && bhi) ? apply(e3 * sc_hi) : 0.0f;
        if (r2 < m_rows) {
            float* yr = sg.y + static_cast<size_t>(r2) * sg.n_rows;
            if (blo) yr[nl] = v_e0;
            if (bhi) yr[nh] = v_e2;
        }
        if (r3 < m_rows) {
            float* yr = sg.y + static_cast<size_t>(r3) * sg.n_rows;
            if (blo) yr[nl] = v_e1;
            if (bhi) yr[nh] = v_e3;
        }
    }
    if (nz_meta != nullptr) {
        uint32_t act_lo = (v_d0 > sparse_eps || v_d1 > sparse_eps || v_e0 > sparse_eps || v_e1 > sparse_eps) ? 1u : 0u;
        uint32_t act_hi = (v_d2 > sparse_eps || v_d3 > sparse_eps || v_e2 > sparse_eps || v_e3 > sparse_eps) ? 1u : 0u;
        act_lo |= __shfl_xor_sync(0xFFFFFFFFu, act_lo, 1);
        act_lo |= __shfl_xor_sync(0xFFFFFFFFu, act_lo, 2);
        act_hi |= __shfl_xor_sync(0xFFFFFFFFu, act_hi, 1);
        act_hi |= __shfl_xor_sync(0xFFFFFFFFu, act_hi, 2);
        uint32_t m_lo = __ballot_sync(0xFFFFFFFFu, (tid == 0u) && (act_lo != 0u));
        uint32_t m_hi = __ballot_sync(0xFFFFFFFFu, (tid == 0u) && (act_hi != 0u));
        uint32_t n_lo = static_cast<uint32_t>(__popc(m_lo));
        uint32_t n_hi = static_cast<uint32_t>(__popc(m_hi));
        uint32_t tot = n_lo + n_hi;
        if (tot > 0u) {
            uint32_t base = 0u;
            if (l == 0u) base = atomicAdd(nz_meta, tot);
            base = __shfl_sync(0xFFFFFFFFu, base, 0);
            uint32_t below = (1u << l) - 1u;
            if (tid == 0u && act_lo != 0u) {
                uint32_t pos = static_cast<uint32_t>(__popc(m_lo & below));
                nz_meta[1u + base + pos] = nl;
            }
            if (tid == 0u && act_hi != 0u) {
                uint32_t pos = n_lo + static_cast<uint32_t>(__popc(m_hi & below));
                nz_meta[1u + base + pos] = nh;
            }
        }
    }
}

// Neuron-major sparse FP8 W2 decode kernel (`W_T[k_cols, n_rows]`, `1 <= m_rows <= MAX_R`):
// Consumes pre-built active-neuron list `nz_meta` (`nz_meta[0] = nnz`, `nz_meta[1..1+nnz]`) so zero
// neurons are skipped BEFORE reading `x` or `W_T` from VRAM!
// `WIDE8 = true` (`r1`, `r4`): `N_TILE = 256` (`32 lanes x 8B = 256B` GDDR7 burst/warp, 2x less `k`/`x` overhead!).
// `WIDE8 = false` (`r8`): `N_TILE = 128` (`32 lanes x 4B = 128B` L2 line/warp, low reg pressure for 8 rows).
// Uses 2-ahead `k` prefetch + 1-ahead `L1::no_allocate` weight prefetch so `nz_meta` never stalls `W_T`.
// Grid: `(ceil(n_rows / N_TILE), split_k, 1)`, Block: `256` (8 warps).
template <uint32_t MAX_R, bool WIDE8>
__device__ __forceinline__ void gemv_fp8_w2_sparse_body(
    float* __restrict__ y,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_t,
    const float* __restrict__ row_scales,
    const uint32_t* __restrict__ nz_meta,
    uint32_t m_rows,
    uint32_t n_rows,
    uint32_t k_cols
) {
    st_pdl_wait();
    uint32_t nnz = nz_meta[0];
    if (nnz == 0u) return;

    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    constexpr uint32_t C_PER_LANE = WIDE8 ? 8u : 4u;
    constexpr uint32_t N_TILE = WIDE8 ? 256u : 128u;
    uint32_t col0 = blockIdx.x * N_TILE + lane * C_PER_LANE;
    bool col_ok = col0 + (C_PER_LANE - 1u) < n_rows;

    auto ld_w = [&](uint32_t k_idx) -> uint2 {
        if (!col_ok) return make_uint2(0u, 0u);
        const uint8_t* p = w_t + static_cast<size_t>(k_idx) * n_rows + col0;
        if constexpr (WIDE8) {
#if __CUDA_ARCH__ >= 800
            uint2 v;
            asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
            return v;
#else
            return __ldg(reinterpret_cast<const uint2*>(p));
#endif
        } else {
#if __CUDA_ARCH__ >= 800
            uint32_t v;
            asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
            return make_uint2(v, 0u);
#else
            return make_uint2(__ldg(reinterpret_cast<const uint32_t*>(p)), 0u);
#endif
        }
    };

    float acc[MAX_R][C_PER_LANE];
    #pragma unroll
    for (uint32_t r = 0u; r < MAX_R; ++r) {
        #pragma unroll
        for (uint32_t c = 0u; c < C_PER_LANE; ++c) acc[r][c] = 0.0f;
    }

    uint32_t stride = gridDim.y * 8u;
    uint32_t idx0 = blockIdx.y * 8u + wid;
    if (idx0 < nnz) {
        uint32_t k0 = __ldg(nz_meta + 1u + idx0);
        uint32_t idx1 = idx0 + stride;
        uint32_t k1 = (idx1 < nnz) ? __ldg(nz_meta + 1u + idx1) : 0u;
        uint2 w_cur = ld_w(k0);
        for (uint32_t idx = idx0; idx < nnz; idx += stride) {
            uint32_t idx_n1 = idx + stride;
            uint32_t idx_n2 = idx + 2u * stride;
            uint2 w_nxt = (idx_n1 < nnz) ? ld_w(k1) : make_uint2(0u, 0u);
            uint32_t k2 = (idx_n2 < nnz) ? __ldg(nz_meta + 1u + idx_n2) : 0u;

            float4 wf0 = decode_fp8x4(w_cur.x);
            float4 wf1 = WIDE8 ? decode_fp8x4(w_cur.y) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (uint32_t r = 0u; r < MAX_R; ++r) {
                if (r < m_rows) {
                    float xr = __ldg(x + static_cast<size_t>(r) * k_cols + k0);
                    acc[r][0] = fmaf(xr, wf0.x, acc[r][0]);
                    acc[r][1] = fmaf(xr, wf0.y, acc[r][1]);
                    acc[r][2] = fmaf(xr, wf0.z, acc[r][2]);
                    acc[r][3] = fmaf(xr, wf0.w, acc[r][3]);
                    if constexpr (WIDE8) {
                        acc[r][4] = fmaf(xr, wf1.x, acc[r][4]);
                        acc[r][5] = fmaf(xr, wf1.y, acc[r][5]);
                        acc[r][6] = fmaf(xr, wf1.z, acc[r][6]);
                        acc[r][7] = fmaf(xr, wf1.w, acc[r][7]);
                    }
                }
            }
            k0 = k1;
            k1 = k2;
            w_cur = w_nxt;
        }
    }

    __shared__ float4 s_red[8][32];
    float4 sc0 = (col_ok && row_scales != nullptr)
        ? __ldg(reinterpret_cast<const float4*>(row_scales + col0))
        : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    float4 sc1 = (WIDE8 && col_ok && row_scales != nullptr)
        ? __ldg(reinterpret_cast<const float4*>(row_scales + col0 + 4u))
        : make_float4(1.0f, 1.0f, 1.0f, 1.0f);

    auto flush4 = [&](uint32_t r, uint32_t off, float a0, float a1, float a2, float a3, float4 sc) {
        s_red[wid][lane] = make_float4(a0, a1, a2, a3);
        __syncthreads();
        if (wid == 0u && col_ok) {
            float4 tot = s_red[0][lane];
            #pragma unroll
            for (uint32_t w = 1u; w < 8u; ++w) {
                float4 v = s_red[w][lane];
                tot.x += v.x; tot.y += v.y; tot.z += v.z; tot.w += v.w;
            }
            tot.x *= sc.x; tot.y *= sc.y; tot.z *= sc.z; tot.w *= sc.w;
            float* yr = y + static_cast<size_t>(r) * n_rows + col0 + off;
            if (gridDim.y == 1u) {
                *reinterpret_cast<float4*>(yr) = tot;
            } else {
                atomicAdd(yr + 0u, tot.x);
                atomicAdd(yr + 1u, tot.y);
                atomicAdd(yr + 2u, tot.z);
                atomicAdd(yr + 3u, tot.w);
            }
        }
        __syncthreads();
    };

    for (uint32_t r = 0u; r < m_rows && r < MAX_R; ++r) {
        flush4(r, 0u, acc[r][0], acc[r][1], acc[r][2], acc[r][3], sc0);
        if constexpr (WIDE8) {
            flush4(r, 4u, acc[r][4], acc[r][5], acc[r][6], acc[r][7], sc1);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void smalltide_gemv_fp8_w2_sparse_r1(
    float* __restrict__ y, const float* __restrict__ x, const uint8_t* __restrict__ w_t,
    const float* __restrict__ row_scales, const uint32_t* __restrict__ nz_meta,
    uint32_t m_rows, uint32_t n_rows, uint32_t k_cols
) {
    gemv_fp8_w2_sparse_body<1u, true>(y, x, w_t, row_scales, nz_meta, m_rows, n_rows, k_cols);
}

extern "C" __global__ __launch_bounds__(256, 4) void smalltide_gemv_fp8_w2_sparse_r4(
    float* __restrict__ y, const float* __restrict__ x, const uint8_t* __restrict__ w_t,
    const float* __restrict__ row_scales, const uint32_t* __restrict__ nz_meta,
    uint32_t m_rows, uint32_t n_rows, uint32_t k_cols
) {
    gemv_fp8_w2_sparse_body<4u, true>(y, x, w_t, row_scales, nz_meta, m_rows, n_rows, k_cols);
}

extern "C" __global__ __launch_bounds__(256, 4) void smalltide_gemv_fp8_w2_sparse_r8(
    float* __restrict__ y, const float* __restrict__ x, const uint8_t* __restrict__ w_t,
    const float* __restrict__ row_scales, const uint32_t* __restrict__ nz_meta,
    uint32_t m_rows, uint32_t n_rows, uint32_t k_cols
) {
    gemv_fp8_w2_sparse_body<8u, false>(y, x, w_t, row_scales, nz_meta, m_rows, n_rows, k_cols);
}

// 16-row neuron-major sparse FP8 W2 decode kernel (`9 <= m_rows <= 16`, e.g. batched MTP `C=4, D=2`
// = 12 rows & `C=8, D=1` = 16 rows). Uses `launch_bounds(256, 2)` (128 regs/thread max) so all 64
// accumulator regs (`acc[16][4]`) stay in registers with zero spills while reading `W_T` ONCE.
extern "C" __global__ __launch_bounds__(256, 2) void smalltide_gemv_fp8_w2_sparse_r16(
    float* __restrict__ y, const float* __restrict__ x, const uint8_t* __restrict__ w_t,
    const float* __restrict__ row_scales, const uint32_t* __restrict__ nz_meta,
    uint32_t m_rows, uint32_t n_rows, uint32_t k_cols
) {
    gemv_fp8_w2_sparse_body<16u, false>(y, x, w_t, row_scales, nz_meta, m_rows, n_rows, k_cols);
}

// Register-efficient zero-SMEM, zero-barrier N=32 per-warp transposed FP8 decode WMMA
// (`m_rows <= 8`, `k_cols % 64 == 0`, each `seg.n_rows % 32 == 0`).
// Reuses every `x` float4 load and FP32->FP16 conversion across TWO 16-row output tiles (32 rows/warp =
// 4x less `x` traffic & converts than N=8, 2x less than N=16) while streaming `x` 1 float4 at a time
// and using 1 base weight pointer + stride + 1-ahead prefetch to stay ~54 regs/thread with ZERO spills!
// Grid: `(ceil(total_rows / (NW * 32)), 1, 1)`, Block: `NW * 32`.
template <uint32_t NW, bool APPLY_RELU2>
__device__ __forceinline__ void gemv_multi_wmma_n32_body(GemvMultiArgs a, uint32_t m_rows, float clamp_scale) {
    uint32_t warp = threadIdx.x >> 5, l = threadIdx.x & 31u;
    uint32_t g = l >> 2, tid = l & 3u;
    uint32_t n0 = (blockIdx.x * NW + warp) * 32u;
    if (n0 >= a.total_rows) return;
    uint32_t si = 0u;
    #pragma unroll
    for (uint32_t i = 1u; i < 8u; ++i) {
        if (i < a.n_seg && n0 >= a.seg[i].row_start) si = i;
    }
    const GemvSeg sg = a.seg[si];
    uint32_t n_local = n0 - sg.row_start;
    uint32_t nl0 = n_local + g;
    uint32_t nh0 = nl0 + 8u;
    uint32_t nl1 = nl0 + 16u;
    uint32_t nh1 = nl0 + 24u;
    bool blo0 = nl0 < sg.n_rows;
    bool bhi0 = nh0 < sg.n_rows;
    bool blo1 = nl1 < sg.n_rows;
    bool bhi1 = nh1 < sg.n_rows;
    size_t s8 = static_cast<size_t>(sg.k_cols) * 8u;
    const uint8_t* wlo0 = reinterpret_cast<const uint8_t*>(sg.w) + static_cast<size_t>(blo0 ? nl0 : 0u) * sg.k_cols;
    bool oka = g < m_rows;
    const float* xr0 = sg.x + static_cast<size_t>(oka ? g : 0u) * sg.k_cols;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    uint4 wl0 = (blo0 && 0u < sg.k_cols) ? __ldg(reinterpret_cast<const uint4*>(wlo0 + tid * 16u)) : zero4;
    uint4 wh0 = (bhi0 && 0u < sg.k_cols) ? __ldg(reinterpret_cast<const uint4*>(wlo0 + s8 + tid * 16u)) : zero4;
    uint4 wl1 = (blo1 && 0u < sg.k_cols) ? __ldg(reinterpret_cast<const uint4*>(wlo0 + 2u * s8 + tid * 16u)) : zero4;
    uint4 wh1 = (bhi1 && 0u < sg.k_cols) ? __ldg(reinterpret_cast<const uint4*>(wlo0 + 3u * s8 + tid * 16u)) : zero4;
    st_pdl_wait();

    for (uint32_t k = 0u; k < sg.k_cols; k += 64u) {
        uint32_t k1 = k + 64u;
        uint4 nwl0 = (blo0 && k1 < sg.k_cols) ? __ldg(reinterpret_cast<const uint4*>(wlo0 + k1 + tid * 16u)) : zero4;
        uint4 nwh0 = (bhi0 && k1 < sg.k_cols) ? __ldg(reinterpret_cast<const uint4*>(wlo0 + s8 + k1 + tid * 16u)) : zero4;
        uint4 nwl1 = (blo1 && k1 < sg.k_cols) ? __ldg(reinterpret_cast<const uint4*>(wlo0 + 2u * s8 + k1 + tid * 16u)) : zero4;
        uint4 nwh1 = (bhi1 && k1 < sg.k_cols) ? __ldg(reinterpret_cast<const uint4*>(wlo0 + 3u * s8 + k1 + tid * 16u)) : zero4;

        const float4* xp = reinterpret_cast<const float4*>(xr0 + k + tid * 16u);
        {
            float4 xv = oka ? __ldg(xp + 0) : make_float4(0, 0, 0, 0);
            uint32_t bx0 = pack_f16x2_rn(xv.x, xv.y);
            uint32_t bx1 = pack_f16x2_rn(xv.z, xv.w);
            st_mma_m16n8k16_f16(d0, d1, d2, d3,
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wl0.x & 0xFFFFu)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wh0.x & 0xFFFFu)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wl0.x >> 16)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wh0.x >> 16)),
                bx0, bx1, d0, d1, d2, d3);
            st_mma_m16n8k16_f16(e0, e1, e2, e3,
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wl1.x & 0xFFFFu)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wh1.x & 0xFFFFu)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wl1.x >> 16)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wh1.x >> 16)),
                bx0, bx1, e0, e1, e2, e3);
        }
        {
            float4 xv = oka ? __ldg(xp + 1) : make_float4(0, 0, 0, 0);
            uint32_t bx0 = pack_f16x2_rn(xv.x, xv.y);
            uint32_t bx1 = pack_f16x2_rn(xv.z, xv.w);
            st_mma_m16n8k16_f16(d0, d1, d2, d3,
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wl0.y & 0xFFFFu)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wh0.y & 0xFFFFu)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wl0.y >> 16)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wh0.y >> 16)),
                bx0, bx1, d0, d1, d2, d3);
            st_mma_m16n8k16_f16(e0, e1, e2, e3,
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wl1.y & 0xFFFFu)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wh1.y & 0xFFFFu)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wl1.y >> 16)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wh1.y >> 16)),
                bx0, bx1, e0, e1, e2, e3);
        }
        {
            float4 xv = oka ? __ldg(xp + 2) : make_float4(0, 0, 0, 0);
            uint32_t bx0 = pack_f16x2_rn(xv.x, xv.y);
            uint32_t bx1 = pack_f16x2_rn(xv.z, xv.w);
            st_mma_m16n8k16_f16(d0, d1, d2, d3,
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wl0.z & 0xFFFFu)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wh0.z & 0xFFFFu)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wl0.z >> 16)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wh0.z >> 16)),
                bx0, bx1, d0, d1, d2, d3);
            st_mma_m16n8k16_f16(e0, e1, e2, e3,
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wl1.z & 0xFFFFu)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wh1.z & 0xFFFFu)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wl1.z >> 16)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wh1.z >> 16)),
                bx0, bx1, e0, e1, e2, e3);
        }
        {
            float4 xv = oka ? __ldg(xp + 3) : make_float4(0, 0, 0, 0);
            uint32_t bx0 = pack_f16x2_rn(xv.x, xv.y);
            uint32_t bx1 = pack_f16x2_rn(xv.z, xv.w);
            st_mma_m16n8k16_f16(d0, d1, d2, d3,
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wl0.w & 0xFFFFu)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wh0.w & 0xFFFFu)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wl0.w >> 16)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wh0.w >> 16)),
                bx0, bx1, d0, d1, d2, d3);
            st_mma_m16n8k16_f16(e0, e1, e2, e3,
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wl1.w & 0xFFFFu)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wh1.w & 0xFFFFu)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wl1.w >> 16)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wh1.w >> 16)),
                bx0, bx1, e0, e1, e2, e3);
        }

        wl0 = nwl0; wh0 = nwh0;
        wl1 = nwl1; wh1 = nwh1;
    }

    uint32_t r0 = tid * 2u;
    uint32_t r1 = r0 + 1u;
    float sc_lo0 = (blo0 && sg.scale) ? __ldg(sg.scale + nl0) : 1.0f;
    float sc_hi0 = (bhi0 && sg.scale) ? __ldg(sg.scale + nh0) : 1.0f;
    float sc_lo1 = (blo1 && sg.scale) ? __ldg(sg.scale + nl1) : 1.0f;
    float sc_hi1 = (bhi1 && sg.scale) ? __ldg(sg.scale + nh1) : 1.0f;
    auto apply = [&](float v) -> float {
        if constexpr (APPLY_RELU2) {
            v = (v <= 0.0f) ? 0.0f : (clamp_scale * tanhf(v / clamp_scale));
            return v * v;
        } else {
            return v;
        }
    };
    if (r0 < m_rows) {
        float* yr = sg.y + static_cast<size_t>(r0) * sg.n_rows;
        if (blo0) yr[nl0] = apply(d0 * sc_lo0);
        if (bhi0) yr[nh0] = apply(d2 * sc_hi0);
        if (blo1) yr[nl1] = apply(e0 * sc_lo1);
        if (bhi1) yr[nh1] = apply(e2 * sc_hi1);
    }
    if (r1 < m_rows) {
        float* yr = sg.y + static_cast<size_t>(r1) * sg.n_rows;
        if (blo0) yr[nl0] = apply(d1 * sc_lo0);
        if (bhi0) yr[nh0] = apply(d3 * sc_hi0);
        if (blo1) yr[nl1] = apply(e1 * sc_lo1);
        if (bhi1) yr[nh1] = apply(e3 * sc_hi1);
    }
}

extern "C" __global__ __launch_bounds__(64, 8) void smalltide_gemv_multi_wmma_n32_nw2(GemvMultiArgs a, uint32_t m_rows) {
    gemv_multi_wmma_n32_body<2u, false>(a, m_rows, 0.0f);
}
extern "C" __global__ __launch_bounds__(64, 8) void smalltide_gemv_multi_wmma_n32_nw2_relu2(GemvMultiArgs a, uint32_t m_rows, float clamp_scale) {
    gemv_multi_wmma_n32_body<2u, true>(a, m_rows, clamp_scale);
}
extern "C" __global__ __launch_bounds__(32, 16) void smalltide_gemv_multi_wmma_n32_nw1(GemvMultiArgs a, uint32_t m_rows) {
    gemv_multi_wmma_n32_body<1u, false>(a, m_rows, 0.0f);
}
extern "C" __global__ __launch_bounds__(32, 16) void smalltide_gemv_multi_wmma_n32_nw1_relu2(GemvMultiArgs a, uint32_t m_rows, float clamp_scale) {
    gemv_multi_wmma_n32_body<1u, true>(a, m_rows, clamp_scale);
}

template <uint32_t RG>
__device__ __forceinline__ void gemv_multi_wmma_bf16_rg(GemvMultiArgs a, uint32_t m_rows) {
    uint32_t warp = threadIdx.x >> 5, l = threadIdx.x & 31u;
    uint32_t g = l >> 2, tid = l & 3u;
    uint32_t n0 = (blockIdx.x * (blockDim.x >> 5) + warp) * 16u;
    if (n0 >= a.total_rows) return;
    uint32_t si = 0u;
    #pragma unroll
    for (uint32_t i = 1u; i < 8u; ++i) {
        if (i < a.n_seg && n0 >= a.seg[i].row_start) si = i;
    }
    const GemvSeg sg = a.seg[si];
    uint32_t n_local = n0 - sg.row_start;
    uint32_t nl = n_local + g, nh = nl + 8u;
    bool blo = nl < sg.n_rows, bhi = nh < sg.n_rows;
    const uint16_t* wlo = reinterpret_cast<const uint16_t*>(sg.w) + static_cast<size_t>(blo ? nl : 0u) * sg.k_cols;
    const uint16_t* whi = reinterpret_cast<const uint16_t*>(sg.w) + static_cast<size_t>(bhi ? nh : 0u) * sg.k_cols;
    const float* xr0[RG]; const float* xr1[RG];
    bool ok0[RG], ok1[RG];
    MmaTile16x16 c[RG];
    #pragma unroll
    for (uint32_t rg = 0u; rg < RG; ++rg) {
        uint32_t ma = 16u * rg + g, mb = ma + 8u;
        ok0[rg] = ma < m_rows; ok1[rg] = mb < m_rows;
        xr0[rg] = sg.x + static_cast<size_t>(ok0[rg] ? ma : 0u) * sg.k_cols;
        xr1[rg] = sg.x + static_cast<size_t>(ok1[rg] ? mb : 0u) * sg.k_cols;
        c[rg] = mma_zero();
    }
    for (uint32_t k = 0u; k < sg.k_cols; k += 16u) {
        uint32_t kb = k + tid * 4u;
        uint2 pl = blo ? *reinterpret_cast<const uint2*>(wlo + kb) : make_uint2(0u, 0u);
        uint2 ph = bhi ? *reinterpret_cast<const uint2*>(whi + kb) : make_uint2(0u, 0u);
        #pragma unroll
        for (uint32_t rg = 0u; rg < RG; ++rg) {
            float4 xa = ok0[rg] ? *reinterpret_cast<const float4*>(xr0[rg] + kb) : make_float4(0, 0, 0, 0);
            float4 xb = ok1[rg] ? *reinterpret_cast<const float4*>(xr1[rg] + kb) : make_float4(0, 0, 0, 0);
            uint32_t a0 = pack_bf16x2_rne(xa.x, xa.y), a2 = pack_bf16x2_rne(xa.z, xa.w);
            uint32_t a1 = pack_bf16x2_rne(xb.x, xb.y), a3 = pack_bf16x2_rne(xb.z, xb.w);
            st_mma_16x16x16_bf16(c[rg], a0, a1, a2, a3, pl.x, pl.y, ph.x, ph.y);
        }
    }
    #pragma unroll
    for (uint32_t rg = 0u; rg < RG; ++rg) {
        store_mma_tile_scaled(sg.y, nullptr, m_rows, sg.n_rows, 16u * rg, n_local, g, tid, c[rg]);
    }
}

extern "C" __global__ void smalltide_gemv_multi_wmma_bf16(GemvMultiArgs a, uint32_t m_rows) { gemv_multi_wmma_bf16_rg<1u>(a, m_rows); }
extern "C" __global__ void smalltide_gemv_multi_wmma_bf16_m32(GemvMultiArgs a, uint32_t m_rows) { gemv_multi_wmma_bf16_rg<2u>(a, m_rows); }
extern "C" __global__ void smalltide_gemv_multi_wmma_bf16_m64(GemvMultiArgs a, uint32_t m_rows) { gemv_multi_wmma_bf16_rg<4u>(a, m_rows); }

#include "stream_ops.cuh"

// ---------------------------------------------------------------------------
// 4. Fused Attention Prep (Decode + Rows), Fused Mix (Decode + Rows),
//    Multi-Item Loop Controllers, and GPU MoE Grouping v3
// ---------------------------------------------------------------------------
struct AttnPrepArgs {
    float* q;
    float* r;
    const float* k_raw;
    const float* v_raw;
    const float* k_dyn;
    const float* v_dyn;
    float* sconv_k;
    float* sconv_v;
    const float* k_w;
    const float* v_w;
    const float* q_scale;
    const float* r_scale;
    const float* rel_proj;
    float* rel_table;
    uint8_t* k_cache;
    float* k_scales;
    uint8_t* v_cache;
    float* v_scales;
    uint32_t n_q;
    uint32_t n_kv;
    uint32_t max_seq;
    uint32_t slot;
    uint32_t rel_extent;
    float qk_thr;
    float rel_thr;
    float tau;
    float eps;
    const uint32_t* page_table;
    uint32_t v_q4;
};

__device__ __forceinline__ float block128_sum(float v, float* sh) {
    v = wave32_sum(v);
    __syncthreads();
    if ((threadIdx.x & 31u) == 0u) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    return sh[0] + sh[1] + sh[2] + sh[3];
}

__device__ __forceinline__ float block128_max(float v, float* sh) {
    v = wave32_max(v);
    __syncthreads();
    if ((threadIdx.x & 31u) == 0u) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    return fmaxf(fmaxf(sh[0], sh[1]), fmaxf(sh[2], sh[3]));
}

__device__ __forceinline__ float sconv_step(
    float* st, const float* w4, const float* dyn, uint32_t c, uint32_t dim, float cur, uint32_t head
) {
    float s0 = st[c], s1 = st[dim + c], s2 = st[2u * dim + c];
    const float4 w = reinterpret_cast<const float4*>(w4)[c];
    float y = fmaf(s0, w.x, fmaf(s1, w.y, fmaf(s2, w.z, cur * w.w)));
    if (dyn != nullptr) {
        const float4 d = reinterpret_cast<const float4*>(dyn)[head];
        y = fmaf(cur, d.x, fmaf(s2, d.y, fmaf(s1, d.z, fmaf(s0, d.w, y))));
        y = (cur + y) * (1.0f / 3.0f);
    } else {
        y = (cur + y) * 0.4472135954999579f;
    }
    st[c] = s1; st[dim + c] = s2; st[2u * dim + c] = cur;
    return y;
}

extern "C" __global__ void smalltide_attn_prep_decode(AttnPrepArgs a) {
    __shared__ float sh[4];
    uint32_t b = blockIdx.x, t = threadIdx.x;
    if (b < a.n_kv) {
        uint32_t h = b, dim = a.n_kv * 128u, c = h * 128u + t;
        float k = sconv_step(a.sconv_k, a.k_w, a.k_dyn, c, dim, a.k_raw[c], h);
        float v = sconv_step(a.sconv_v, a.v_w, a.v_dyn, c, dim, a.v_raw[c], h);
        float kn = sqrtf(block128_sum(k * k, sh)) + 1e-6f;
        k *= fminf(a.qk_thr / kn, 1.0f);
        float vs = block128_sum(v * v, sh);
        v *= rsqrtf(vs / 128.0f + a.eps);
        float km = block128_max(fabsf(k), sh);
        float ks = (km > 0.0f) ? km / 448.0f : 1.0f;
        size_t si = static_cast<size_t>(kv_phys(a.page_table, a.slot)) * a.n_kv + h;
        if (t == 0u) a.k_scales[si] = ks;
        a.k_cache[si * 128u + t] = encode_fp8_e4m3fn(k / ks);
        if (a.v_q4 != 0u) {
            kv_store_v_q4(a.v_cache, a.v_scales, si, t, v);
        } else {
            float vm = block128_max(fabsf(v), sh);
            float vsc = (vm > 0.0f) ? vm / 448.0f : 1.0f;
            if (t == 0u) a.v_scales[si] = vsc;
            a.v_cache[si * 128u + t] = encode_fp8_e4m3fn(v / vsc);
        }
        return;
    }
    b -= a.n_kv;
    if (b < a.n_q) {
        float* row = a.q + b * 128u;
        float x = row[t] * a.q_scale[b * 128u + t];
        float n = sqrtf(block128_sum(x * x, sh)) + 1e-6f;
        row[t] = x * fminf(a.qk_thr / n, 1.0f) * a.tau;
        return;
    }
    b -= a.n_q;
    if (b < a.n_q) {
        __shared__ float rr[16];
        float x = (t < 16u) ? a.r[b * 16u + t] * a.r_scale[b * 16u + t] : 0.0f;
        float n = sqrtf(block128_sum(x * x, sh)) + 1e-6f;
        float y = x * fminf(a.rel_thr / n, 1.0f) * a.tau;
        if (t < 16u) { a.r[b * 16u + t] = y; rr[t] = y; }
        __syncthreads();
        for (uint32_t d = t; d < a.rel_extent; d += 128u) {
            const float4* pr = reinterpret_cast<const float4*>(a.rel_proj + static_cast<size_t>(d) * 16u);
            float acc = 0.0f;
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                float4 pv = pr[i];
                acc = fmaf(pv.x, rr[4u * i], fmaf(pv.y, rr[4u * i + 1u], fmaf(pv.z, rr[4u * i + 2u], fmaf(pv.w, rr[4u * i + 3u], acc))));
            }
            a.rel_table[static_cast<size_t>(b) * a.rel_extent + d] = acc;
        }
    }
}

struct AttnPrepRowsExt {
    float* hist_k;
    float* hist_v;
    uint32_t pos0;
    uint32_t is_local;
    uint32_t rows;
    float tau_alpha;
    float tau_floor;
};

__device__ __forceinline__ float prep_tau(const AttnPrepRowsExt& e, uint32_t row) {
    if (e.tau_alpha == 0.0f) return 1.0f;
    float p = static_cast<float>(e.pos0 + row) + 1.0f;
    return 1.0f + e.tau_alpha * logf(fmaxf(p / e.tau_floor, 1.0f));
}

__device__ __forceinline__ void attn_prep_rows_body(const AttnPrepArgs& a, const AttnPrepRowsExt& e, uint32_t b) {
    __shared__ float sh[4];
    uint32_t t = threadIdx.x;
    if (b < a.n_kv) {
        uint32_t h = b, dim = a.n_kv * 128u, c = h * 128u + t;
        if (e.hist_k != nullptr) {
            #pragma unroll
            for (uint32_t j = 0u; j < 3u; ++j) {
                e.hist_k[j * dim + c] = a.sconv_k[j * dim + c];
                e.hist_v[j * dim + c] = a.sconv_v[j * dim + c];
            }
        }
        for (uint32_t r = 0u; r < e.rows; ++r) {
            float kr = a.k_raw[static_cast<size_t>(r) * dim + c], vr = a.v_raw[static_cast<size_t>(r) * dim + c];
            if (e.hist_k != nullptr) {
                e.hist_k[static_cast<size_t>(3u + r) * dim + c] = kr;
                e.hist_v[static_cast<size_t>(3u + r) * dim + c] = vr;
            }
            const float* kd = (a.k_dyn != nullptr) ? a.k_dyn + static_cast<size_t>(r) * a.n_kv * 4u : nullptr;
            const float* vd = (a.v_dyn != nullptr) ? a.v_dyn + static_cast<size_t>(r) * a.n_kv * 4u : nullptr;
            float k = sconv_step(a.sconv_k, a.k_w, kd, c, dim, kr, h);
            float v = sconv_step(a.sconv_v, a.v_w, vd, c, dim, vr, h);
            float kn = sqrtf(block128_sum(k * k, sh)) + 1e-6f;
            k *= fminf(a.qk_thr / kn, 1.0f);
            float vs = block128_sum(v * v, sh);
            v *= rsqrtf(vs / 128.0f + a.eps);
            float km = block128_max(fabsf(k), sh);
            float ks = (km > 0.0f) ? km / 448.0f : 1.0f;
            uint32_t pos = e.pos0 + r;
            uint32_t slot = (e.is_local != 0u) ? (pos % a.max_seq) : pos;
            size_t si = static_cast<size_t>(kv_phys(a.page_table, slot)) * a.n_kv + h;
            if (t == 0u) a.k_scales[si] = ks;
            a.k_cache[si * 128u + t] = encode_fp8_e4m3fn(k / ks);
            if (a.v_q4 != 0u) {
                kv_store_v_q4(a.v_cache, a.v_scales, si, t, v);
            } else {
                float vm = block128_max(fabsf(v), sh);
                float vsc = (vm > 0.0f) ? vm / 448.0f : 1.0f;
                if (t == 0u) a.v_scales[si] = vsc;
                a.v_cache[si * 128u + t] = encode_fp8_e4m3fn(v / vsc);
            }
        }
        return;
    }
    b -= a.n_kv;
    uint32_t nqr = a.n_q * e.rows;
    if (b < nqr) {
        uint32_t row = b / a.n_q, head = b % a.n_q;
        float* p = a.q + static_cast<size_t>(b) * 128u;
        float x = p[t] * a.q_scale[head * 128u + t];
        float n = sqrtf(block128_sum(x * x, sh)) + 1e-6f;
        p[t] = x * (fminf(a.qk_thr / n, 1.0f) * prep_tau(e, row));
        return;
    }
    b -= nqr;
    if (b < nqr) {
        uint32_t row = b / a.n_q, head = b % a.n_q;
        __shared__ float rr[16];
        float x = (t < 16u) ? a.r[static_cast<size_t>(b) * 16u + t] * a.r_scale[head * 16u + t] : 0.0f;
        float n = sqrtf(block128_sum(x * x, sh)) + 1e-6f;
        float y = x * (fminf(a.rel_thr / n, 1.0f) * prep_tau(e, row));
        if (t < 16u) { a.r[static_cast<size_t>(b) * 16u + t] = y; rr[t] = y; }
        __syncthreads();
        for (uint32_t d = t; d < a.rel_extent; d += 128u) {
            const float4* pr = reinterpret_cast<const float4*>(a.rel_proj + static_cast<size_t>(d) * 16u);
            float acc = 0.0f;
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                float4 pv = pr[i];
                acc = fmaf(pv.x, rr[4u * i], fmaf(pv.y, rr[4u * i + 1u], fmaf(pv.z, rr[4u * i + 2u], fmaf(pv.w, rr[4u * i + 3u], acc))));
            }
            a.rel_table[static_cast<size_t>(b) * a.rel_extent + d] = acc;
        }
    }
}

extern "C" __global__ void smalltide_attn_prep_rows(AttnPrepArgs a, AttnPrepRowsExt e) {
    attn_prep_rows_body(a, e, blockIdx.x);
}

struct AttnPrepSlice {
    const uint32_t* page_table;
    float* q;
    float* r;
    const float* k_raw;
    const float* v_raw;
    const float* k_dyn;
    const float* v_dyn;
    float* sconv_k;
    float* sconv_v;
    float* rel_table;
    uint8_t* k_cache;
    float* k_scales;
    uint8_t* v_cache;
    float* v_scales;
    float* hist_k;
    float* hist_v;
    uint32_t max_seq;
    uint32_t pos0;
    uint32_t rows;
    uint32_t _pad;
};

struct AttnPrepMultiArgs {
    const float* k_w;
    const float* v_w;
    const float* q_scale;
    const float* r_scale;
    const float* rel_proj;
    uint32_t n_q;
    uint32_t n_kv;
    uint32_t rel_extent;
    float qk_thr;
    float rel_thr;
    float eps;
    uint32_t is_local;
    uint32_t v_q4;
    float tau_alpha;
    float tau_floor;
    uint32_t n_slices;
    AttnPrepSlice sl[8];
};

extern "C" __global__ void smalltide_attn_prep_rows_multi(AttnPrepMultiArgs m) {
    const uint32_t si = blockIdx.y;
    if (si >= m.n_slices) return;
    const AttnPrepSlice& s = m.sl[si];
    AttnPrepArgs a;
    a.page_table = s.page_table;
    a.q = s.q; a.r = s.r; a.k_raw = s.k_raw; a.v_raw = s.v_raw;
    a.k_dyn = s.k_dyn; a.v_dyn = s.v_dyn;
    a.sconv_k = s.sconv_k; a.sconv_v = s.sconv_v;
    a.k_w = m.k_w; a.v_w = m.v_w;
    a.q_scale = m.q_scale; a.r_scale = m.r_scale; a.rel_proj = m.rel_proj;
    a.rel_table = s.rel_table;
    a.k_cache = s.k_cache; a.k_scales = s.k_scales; a.v_cache = s.v_cache; a.v_scales = s.v_scales;
    a.n_q = m.n_q; a.n_kv = m.n_kv; a.max_seq = s.max_seq; a.slot = 0u;
    a.rel_extent = m.rel_extent; a.qk_thr = m.qk_thr; a.rel_thr = m.rel_thr;
    a.tau = 1.0f; a.eps = m.eps; a.v_q4 = m.v_q4;
    AttnPrepRowsExt e;
    e.hist_k = s.hist_k; e.hist_v = s.hist_v;
    e.pos0 = s.pos0; e.is_local = m.is_local; e.rows = s.rows;
    e.tau_alpha = m.tau_alpha; e.tau_floor = m.tau_floor;
    attn_prep_rows_body(a, e, blockIdx.x);
}

struct FusedMixArgs {
    float* cur;
    const float* o_raw;
    float* sconv_state;
    const float* sconv_w;
    const float* residual;
    float* blocks;
    float* copy_out;
    const float* queries;
    float* mix_out;
    const float* norm_w0;
    const float* norm_w1;
    const float* norm_w2;
    float* norm_out;
    uint32_t nb;
    uint32_t boundary;
    uint32_t nq;
    uint32_t hidden;
    float eps;
};

__device__ __forceinline__ void fm_reduce4(float v0, float v1, float v2, float v3, float (*red)[32], float* out) {
    uint32_t lane = threadIdx.x & 31u, w = threadIdx.x >> 5;
    v0 = wave32_sum(v0); v1 = wave32_sum(v1); v2 = wave32_sum(v2); v3 = wave32_sum(v3);
    if (lane == 0u) { red[0][w] = v0; red[1][w] = v1; red[2][w] = v2; red[3][w] = v3; }
    __syncthreads();
    if (threadIdx.x < 4u) {
        float s = 0.0f;
        for (uint32_t k = 0u; k < (blockDim.x >> 5); ++k) s += red[threadIdx.x][k];
        out[threadIdx.x] = s;
    }
    __syncthreads();
}

extern "C" __global__ void smalltide_fused_mix_decode(FusedMixArgs a) {
    __shared__ float red[4][32];
    __shared__ float tot[4];
    __shared__ float s_inv[16];
    __shared__ float s_w[16][3];
    const uint32_t H = a.hidden, nt = blockDim.x, t = threadIdx.x;
    float c[3];
    #pragma unroll
    for (uint32_t e = 0u; e < 3u; ++e) {
        uint32_t h = t + e * nt;
        c[e] = (h < H) ? a.cur[h] : 0.0f;
    }
    uint32_t nbm = a.nb;
    if (a.o_raw != nullptr) {
        #pragma unroll
        for (uint32_t e = 0u; e < 3u; ++e) {
            uint32_t h = t + e * nt;
            if (h < H) {
                float s0 = a.sconv_state[h], s1 = a.sconv_state[H + h], s2 = a.sconv_state[2u * H + h];
                float xin = a.o_raw[h];
                const float4 w = reinterpret_cast<const float4*>(a.sconv_w)[h];
                float y = fmaf(s0, w.x, fmaf(s1, w.y, fmaf(s2, w.z, xin * w.w)));
                y = (xin + y) * 0.4472135954999579f;
                a.sconv_state[h] = s1; a.sconv_state[H + h] = s2; a.sconv_state[2u * H + h] = xin;
                float res = a.residual[h];
                if (a.boundary != 0u) {
                    a.blocks[static_cast<size_t>(a.nb) * H + h] = res;
                    c[e] = y;
                } else {
                    c[e] = res + y;
                }
                a.cur[h] = c[e];
            }
        }
        if (a.boundary != 0u) nbm = a.nb + 1u;
    }
    if (a.copy_out != nullptr) {
        #pragma unroll
        for (uint32_t e = 0u; e < 3u; ++e) {
            uint32_t h = t + e * nt;
            if (h < H) a.copy_out[h] = c[e];
        }
    }
    const uint32_t nq = a.nq;
    float m[3][3];
    if (a.queries == nullptr) {
        #pragma unroll
        for (uint32_t q = 0u; q < 3u; ++q)
            #pragma unroll
            for (uint32_t e = 0u; e < 3u; ++e) m[q][e] = c[e];
    } else {
        float inv_sqrt_h = rsqrtf(static_cast<float>(H));
        float qv[3][3];
        #pragma unroll
        for (uint32_t q = 0u; q < 3u; ++q)
            #pragma unroll
            for (uint32_t e = 0u; e < 3u; ++e) {
                uint32_t h = t + e * nt;
                qv[q][e] = (q < nq && h < H) ? a.queries[static_cast<size_t>(q) * H + h] : 0.0f;
            }
        for (uint32_t s = 0u; s <= nbm; ++s) {
            float sq = 0.0f, d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
            #pragma unroll
            for (uint32_t e = 0u; e < 3u; ++e) {
                uint32_t h = t + e * nt;
                float x = (h < H) ? ((s < nbm) ? a.blocks[static_cast<size_t>(s) * H + h] : c[e]) : 0.0f;
                sq = fmaf(x, x, sq);
                d0 = fmaf(x, qv[0][e], d0); d1 = fmaf(x, qv[1][e], d1); d2 = fmaf(x, qv[2][e], d2);
            }
            fm_reduce4(sq, d0, d1, d2, red, tot);
            if (t == 0u) {
                float ir = rsqrtf(tot[0] / static_cast<float>(H) + a.eps);
                s_inv[s] = ir;
                s_w[s][0] = tot[1] * ir * inv_sqrt_h;
                s_w[s][1] = tot[2] * ir * inv_sqrt_h;
                s_w[s][2] = tot[3] * ir * inv_sqrt_h;
            }
            __syncthreads();
        }
        if (t < nq) {
            float mx = s_w[0][t];
            for (uint32_t s = 1u; s <= nbm; ++s) mx = fmaxf(mx, s_w[s][t]);
            float sum = 0.0f;
            for (uint32_t s = 0u; s <= nbm; ++s) { float e_ = expf(s_w[s][t] - mx); s_w[s][t] = e_; sum += e_; }
            float inv = 1.0f / fmaxf(sum, 1e-12f);
            for (uint32_t s = 0u; s <= nbm; ++s) s_w[s][t] *= inv;
        }
        __syncthreads();
        #pragma unroll
        for (uint32_t q = 0u; q < 3u; ++q)
            #pragma unroll
            for (uint32_t e = 0u; e < 3u; ++e) m[q][e] = 0.0f;
        for (uint32_t s = 0u; s <= nbm; ++s) {
            float ir = s_inv[s];
            float w0 = s_w[s][0], w1 = s_w[s][1], w2 = s_w[s][2];
            #pragma unroll
            for (uint32_t e = 0u; e < 3u; ++e) {
                uint32_t h = t + e * nt;
                float x = (h < H) ? ((s < nbm) ? a.blocks[static_cast<size_t>(s) * H + h] : c[e]) * ir : 0.0f;
                m[0][e] = fmaf(w0, x, m[0][e]); m[1][e] = fmaf(w1, x, m[1][e]); m[2][e] = fmaf(w2, x, m[2][e]);
            }
        }
    }
    #pragma unroll
    for (uint32_t q = 0u; q < 3u; ++q) {
        if (q >= nq) break;
        if (a.mix_out != nullptr) {
            #pragma unroll
            for (uint32_t e = 0u; e < 3u; ++e) {
                uint32_t h = t + e * nt;
                if (h < H) a.mix_out[static_cast<size_t>(q) * H + h] = m[q][e];
            }
        }
        const float* nw = (q == 0u) ? a.norm_w0 : ((q == 1u) ? a.norm_w1 : a.norm_w2);
        if (nw != nullptr) {
            float sq = 0.0f;
            #pragma unroll
            for (uint32_t e = 0u; e < 3u; ++e) sq = fmaf(m[q][e], m[q][e], sq);
            fm_reduce4(sq, 0.0f, 0.0f, 0.0f, red, tot);
            float ir = rsqrtf(tot[0] / static_cast<float>(H) + a.eps);
            #pragma unroll
            for (uint32_t e = 0u; e < 3u; ++e) {
                uint32_t h = t + e * nt;
                if (h < H) a.norm_out[static_cast<size_t>(q) * H + h] = m[q][e] * ir * nw[h];
            }
        }
    }
}

struct MixRowsArgs {
    float* cur;
    const float* add_src;
    const float* residual;
    float* blocks;
    float* copy_out;
    const float* queries;
    float* mix_out;
    const float* norm_w0;
    const float* norm_w1;
    const float* norm_w2;
    float* norm_out;
    uint32_t nb;
    uint32_t boundary;
    uint32_t nq;
    uint32_t hidden;
    uint32_t rows;
    float eps;
    const float* sconv_x;
    const float* sconv_state;
    const float* sconv_w;
    float* sconv_hist;
};

extern "C" __global__ void smalltide_mix_rows(MixRowsArgs a) {
    // Vectorized float4 path (launched with 192 threads = 6 warps for H = 2304, or 256 threads = 8
    // warps for any H % 4 == 0 && H <= 3072): each thread holds 3 float4s (12 elements), cutting
    // load/store instructions 4x and shrinking the barrier from 32 warps to 6-8 warps.
    __shared__ float red[36][8];
    __shared__ float tot[4];
    __shared__ float s_inv[16];
    __shared__ float s_w[16][3];
    const uint32_t H = a.hidden, H4 = H >> 2, nt = blockDim.x, t = threadIdx.x, r = blockIdx.x, M = a.rows;
    const uint32_t nwarps = nt >> 5, wid = t >> 5, lane = t & 31u;
    const size_t ro4 = static_cast<size_t>(r) * H4;
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 c[3];
    uint32_t nbm = a.nb;
    if (a.sconv_x != nullptr) {
        // Fused static causal K=4 short-conv directly from `o_raw` + read-only `sconv_state`,
        // writing `sconv_hist` for unconditional `sconv_rewind` (eliminates `sconv_k4_rows_f32` + `sconv_tmp`).
        const float4* res4 = reinterpret_cast<const float4*>(a.residual) + ro4;
        const float4* sx4 = reinterpret_cast<const float4*>(a.sconv_x);
        const float4* st4 = reinterpret_cast<const float4*>(a.sconv_state);
        const float4* sw4 = reinterpret_cast<const float4*>(a.sconv_w);
        float4* sh4 = reinterpret_cast<float4*>(a.sconv_hist);
        float4* cur4 = reinterpret_cast<float4*>(a.cur) + ro4;
        float4* blk4 = (a.boundary != 0u)
            ? reinterpret_cast<float4*>(a.blocks) + (static_cast<size_t>(a.nb) * M + r) * H4
            : nullptr;
        const float k_scale = 0.4472135954999579f;
        #pragma unroll
        for (uint32_t e = 0u; e < 3u; ++e) {
            uint32_t h4 = t + e * nt;
            c[e] = z4;
            if (h4 < H4) {
                float4 xcur = __ldg(sx4 + ro4 + h4);
                float4 s0 = (r >= 3u) ? __ldg(sx4 + static_cast<size_t>(r - 3u) * H4 + h4) : __ldg(st4 + static_cast<size_t>(r) * H4 + h4);
                float4 s1 = (r >= 2u) ? __ldg(sx4 + static_cast<size_t>(r - 2u) * H4 + h4) : __ldg(st4 + static_cast<size_t>(r + 1u) * H4 + h4);
                float4 s2 = (r >= 1u) ? __ldg(sx4 + static_cast<size_t>(r - 1u) * H4 + h4) : __ldg(st4 + static_cast<size_t>(r + 2u) * H4 + h4);
                if (sh4 != nullptr) {
                    if (r == 0u) {
                        sh4[h4] = s0;
                        sh4[static_cast<size_t>(H4) + h4] = s1;
                        sh4[static_cast<size_t>(2u * H4) + h4] = s2;
                    }
                    sh4[static_cast<size_t>(3u + r) * H4 + h4] = xcur;
                }
                const float4* wp = sw4 + (h4 << 2);
                const float4 w0 = __ldg(wp + 0u), w1 = __ldg(wp + 1u), w2 = __ldg(wp + 2u), w3 = __ldg(wp + 3u);
                float4 yv = make_float4(
                    (xcur.x + fmaf(s0.x, w0.x, fmaf(s1.x, w0.y, fmaf(s2.x, w0.z, xcur.x * w0.w)))) * k_scale,
                    (xcur.y + fmaf(s0.y, w1.x, fmaf(s1.y, w1.y, fmaf(s2.y, w1.z, xcur.y * w1.w)))) * k_scale,
                    (xcur.z + fmaf(s0.z, w2.x, fmaf(s1.z, w2.y, fmaf(s2.z, w2.z, xcur.z * w2.w)))) * k_scale,
                    (xcur.w + fmaf(s0.w, w3.x, fmaf(s1.w, w3.y, fmaf(s2.w, w3.z, xcur.w * w3.w)))) * k_scale
                );
                float4 rv = res4[h4];
                if (a.boundary != 0u) {
                    blk4[h4] = rv;
                    c[e] = yv;
                } else {
                    c[e] = make_float4(rv.x + yv.x, rv.y + yv.y, rv.z + yv.z, rv.w + yv.w);
                }
                cur4[h4] = c[e];
            }
        }
        if (a.boundary != 0u) nbm = a.nb + 1u;
    } else if (a.add_src != nullptr) {
        const float4* res4 = reinterpret_cast<const float4*>(a.residual) + ro4;
        const float4* add4 = reinterpret_cast<const float4*>(a.add_src) + ro4;
        float4* cur4 = reinterpret_cast<float4*>(a.cur) + ro4;
        float4* blk4 = (a.boundary != 0u)
            ? reinterpret_cast<float4*>(a.blocks) + (static_cast<size_t>(a.nb) * M + r) * H4
            : nullptr;
        #pragma unroll
        for (uint32_t e = 0u; e < 3u; ++e) {
            uint32_t h4 = t + e * nt;
            c[e] = z4;
            if (h4 < H4) {
                float4 rv = res4[h4], yv = add4[h4];
                if (a.boundary != 0u) {
                    blk4[h4] = rv;
                    c[e] = yv;
                } else {
                    c[e] = make_float4(rv.x + yv.x, rv.y + yv.y, rv.z + yv.z, rv.w + yv.w);
                }
                cur4[h4] = c[e];
            }
        }
        if (a.boundary != 0u) nbm = a.nb + 1u;
    } else {
        const float4* cur4 = reinterpret_cast<const float4*>(a.cur) + ro4;
        #pragma unroll
        for (uint32_t e = 0u; e < 3u; ++e) {
            uint32_t h4 = t + e * nt;
            c[e] = (h4 < H4) ? cur4[h4] : z4;
        }
    }
    if (a.copy_out != nullptr) {
        float4* cp4 = reinterpret_cast<float4*>(a.copy_out) + ro4;
        #pragma unroll
        for (uint32_t e = 0u; e < 3u; ++e) {
            uint32_t h4 = t + e * nt;
            if (h4 < H4) cp4[h4] = c[e];
        }
    }
    const uint32_t nq = a.nq;
    float4 m[3][3];
    if (a.queries == nullptr) {
        #pragma unroll
        for (uint32_t q = 0u; q < 3u; ++q)
            #pragma unroll
            for (uint32_t e = 0u; e < 3u; ++e) m[q][e] = c[e];
    } else if (nq == 1u) {
        // Specialized nq == 1 fast path (MoE AttnRes, 50% of calls): cuts register pressure from
        // ~180 regs (spilling xb[9][3]) to ~40 regs (zero local-memory spills) and halves shuffles.
        const float inv_sqrt_h = rsqrtf(static_cast<float>(H));
        const float4* q4 = reinterpret_cast<const float4*>(a.queries);
        float4 qv0[3];
        #pragma unroll
        for (uint32_t e = 0u; e < 3u; ++e) {
            uint32_t h4 = t + e * nt;
            qv0[e] = (h4 < H4) ? __ldg(q4 + h4) : z4;
        }
        const float4* blks4 = reinterpret_cast<const float4*>(a.blocks);
        for (uint32_t s = 0u; s <= nbm; ++s) {
            const float4* bs = (s < nbm) ? (blks4 + (static_cast<size_t>(s) * M + r) * H4) : nullptr;
            float sq = 0.0f, d0 = 0.0f;
            #pragma unroll
            for (uint32_t e = 0u; e < 3u; ++e) {
                uint32_t h4 = t + e * nt;
                float4 x = (h4 < H4) ? ((s < nbm) ? __ldg(bs + h4) : c[e]) : z4;
                sq = fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, fmaf(x.w, x.w, sq))));
                d0 = fmaf(x.x, qv0[e].x, fmaf(x.y, qv0[e].y, fmaf(x.z, qv0[e].z, fmaf(x.w, qv0[e].w, d0))));
            }
            sq = wave32_sum(sq); d0 = wave32_sum(d0);
            if (lane == 0u) {
                red[2u * s][wid] = sq; red[2u * s + 1u][wid] = d0;
            }
        }
        __syncthreads();
        if (t <= nbm) {
            float acc0 = 0.0f, acc1 = 0.0f;
            for (uint32_t w = 0u; w < nwarps; ++w) {
                acc0 += red[2u * t][w];
                acc1 += red[2u * t + 1u][w];
            }
            float ir = rsqrtf(acc0 / static_cast<float>(H) + a.eps);
            s_inv[t] = ir;
            s_w[t][0] = acc1 * ir * inv_sqrt_h;
        }
        __syncthreads();
        if (t == 0u) {
            float mx = s_w[0][0];
            for (uint32_t s = 1u; s <= nbm; ++s) mx = fmaxf(mx, s_w[s][0]);
            float sum = 0.0f;
            for (uint32_t s = 0u; s <= nbm; ++s) { float e_ = expf(s_w[s][0] - mx); s_w[s][0] = e_; sum += e_; }
            float inv = 1.0f / fmaxf(sum, 1e-12f);
            for (uint32_t s = 0u; s <= nbm; ++s) s_w[s][0] *= inv;
        }
        __syncthreads();
        #pragma unroll
        for (uint32_t e = 0u; e < 3u; ++e) m[0][e] = z4;
        for (uint32_t s = 0u; s <= nbm; ++s) {
            const float4* bs = (s < nbm) ? (blks4 + (static_cast<size_t>(s) * M + r) * H4) : nullptr;
            float w0 = s_w[s][0] * s_inv[s];
            #pragma unroll
            for (uint32_t e = 0u; e < 3u; ++e) {
                uint32_t h4 = t + e * nt;
                float4 x = (h4 < H4) ? ((s < nbm) ? __ldg(bs + h4) : c[e]) : z4;
                m[0][e].x = fmaf(w0, x.x, m[0][e].x); m[0][e].y = fmaf(w0, x.y, m[0][e].y);
                m[0][e].z = fmaf(w0, x.z, m[0][e].z); m[0][e].w = fmaf(w0, x.w, m[0][e].w);
            }
        }
    } else {
        // Multi-query (nq <= 3, Attn Q/K/V AttnRes): re-reads L1/L2-hot `blocks` instead of
        // holding xb[9][3] (108 regs), eliminating local-memory register spills.
        const float inv_sqrt_h = rsqrtf(static_cast<float>(H));
        const float4* q4 = reinterpret_cast<const float4*>(a.queries);
        float4 qv[3][3];
        #pragma unroll
        for (uint32_t q = 0u; q < 3u; ++q) {
            #pragma unroll
            for (uint32_t e = 0u; e < 3u; ++e) {
                uint32_t h4 = t + e * nt;
                qv[q][e] = (q < nq && h4 < H4) ? __ldg(q4 + static_cast<size_t>(q) * H4 + h4) : z4;
            }
        }
        const float4* blks4 = reinterpret_cast<const float4*>(a.blocks);
        for (uint32_t s = 0u; s <= nbm; ++s) {
            const float4* bs = (s < nbm) ? (blks4 + (static_cast<size_t>(s) * M + r) * H4) : nullptr;
            float sq = 0.0f, d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
            #pragma unroll
            for (uint32_t e = 0u; e < 3u; ++e) {
                uint32_t h4 = t + e * nt;
                float4 x = (h4 < H4) ? ((s < nbm) ? __ldg(bs + h4) : c[e]) : z4;
                sq = fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, fmaf(x.w, x.w, sq))));
                d0 = fmaf(x.x, qv[0][e].x, fmaf(x.y, qv[0][e].y, fmaf(x.z, qv[0][e].z, fmaf(x.w, qv[0][e].w, d0))));
                d1 = fmaf(x.x, qv[1][e].x, fmaf(x.y, qv[1][e].y, fmaf(x.z, qv[1][e].z, fmaf(x.w, qv[1][e].w, d1))));
                d2 = fmaf(x.x, qv[2][e].x, fmaf(x.y, qv[2][e].y, fmaf(x.z, qv[2][e].z, fmaf(x.w, qv[2][e].w, d2))));
            }
            sq = wave32_sum(sq); d0 = wave32_sum(d0); d1 = wave32_sum(d1); d2 = wave32_sum(d2);
            if (lane == 0u) {
                red[4u * s][wid] = sq; red[4u * s + 1u][wid] = d0; red[4u * s + 2u][wid] = d1; red[4u * s + 3u][wid] = d2;
            }
        }
        __syncthreads();
        if (t <= nbm) {
            float tt[4];
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                float acc = 0.0f;
                for (uint32_t w = 0u; w < nwarps; ++w) acc += red[4u * t + j][w];
                tt[j] = acc;
            }
            float ir = rsqrtf(tt[0] / static_cast<float>(H) + a.eps);
            s_inv[t] = ir;
            s_w[t][0] = tt[1] * ir * inv_sqrt_h;
            s_w[t][1] = tt[2] * ir * inv_sqrt_h;
            s_w[t][2] = tt[3] * ir * inv_sqrt_h;
        }
        __syncthreads();
        if (t < nq) {
            float mx = s_w[0][t];
            for (uint32_t s = 1u; s <= nbm; ++s) mx = fmaxf(mx, s_w[s][t]);
            float sum = 0.0f;
            for (uint32_t s = 0u; s <= nbm; ++s) { float e_ = expf(s_w[s][t] - mx); s_w[s][t] = e_; sum += e_; }
            float inv = 1.0f / fmaxf(sum, 1e-12f);
            for (uint32_t s = 0u; s <= nbm; ++s) s_w[s][t] *= inv;
        }
        __syncthreads();
        #pragma unroll
        for (uint32_t q = 0u; q < 3u; ++q)
            #pragma unroll
            for (uint32_t e = 0u; e < 3u; ++e) m[q][e] = z4;
        for (uint32_t s = 0u; s <= nbm; ++s) {
            const float4* bs = (s < nbm) ? (blks4 + (static_cast<size_t>(s) * M + r) * H4) : nullptr;
            float ir = s_inv[s];
            float w0 = s_w[s][0] * ir, w1 = s_w[s][1] * ir, w2 = s_w[s][2] * ir;
            #pragma unroll
            for (uint32_t e = 0u; e < 3u; ++e) {
                uint32_t h4 = t + e * nt;
                float4 x = (h4 < H4) ? ((s < nbm) ? __ldg(bs + h4) : c[e]) : z4;
                m[0][e].x = fmaf(w0, x.x, m[0][e].x); m[0][e].y = fmaf(w0, x.y, m[0][e].y);
                m[0][e].z = fmaf(w0, x.z, m[0][e].z); m[0][e].w = fmaf(w0, x.w, m[0][e].w);
                m[1][e].x = fmaf(w1, x.x, m[1][e].x); m[1][e].y = fmaf(w1, x.y, m[1][e].y);
                m[1][e].z = fmaf(w1, x.z, m[1][e].z); m[1][e].w = fmaf(w1, x.w, m[1][e].w);
                m[2][e].x = fmaf(w2, x.x, m[2][e].x); m[2][e].y = fmaf(w2, x.y, m[2][e].y);
                m[2][e].z = fmaf(w2, x.z, m[2][e].z); m[2][e].w = fmaf(w2, x.w, m[2][e].w);
            }
        }
    }
    const float* const nws[3] = {a.norm_w0, a.norm_w1, a.norm_w2};
    #pragma unroll
    for (uint32_t q = 0u; q < 3u; ++q) {
        if (q >= nq) break;
        const size_t qo4 = (static_cast<size_t>(q) * M + r) * H4;
        if (a.mix_out != nullptr) {
            float4* mo4 = reinterpret_cast<float4*>(a.mix_out) + qo4;
            #pragma unroll
            for (uint32_t e = 0u; e < 3u; ++e) {
                uint32_t h4 = t + e * nt;
                if (h4 < H4) mo4[h4] = m[q][e];
            }
        }
        if (nws[q] != nullptr) {
            float sq = 0.0f;
            #pragma unroll
            for (uint32_t e = 0u; e < 3u; ++e) {
                float4 v = m[q][e];
                sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
            }
            sq = wave32_sum(sq);
            if (lane == 0u) red[q][wid] = sq;
        }
    }
    __syncthreads();
    if (t < 3u && t < nq && nws[t] != nullptr) {
        float acc = 0.0f;
        for (uint32_t w = 0u; w < nwarps; ++w) acc += red[t][w];
        tot[t] = acc;
    }
    __syncthreads();
    #pragma unroll
    for (uint32_t q = 0u; q < 3u; ++q) {
        if (q >= nq) break;
        const float* nw = nws[q];
        if (nw != nullptr) {
            const size_t qo4 = (static_cast<size_t>(q) * M + r) * H4;
            const float4* nw4 = reinterpret_cast<const float4*>(nw);
            float4* no4 = reinterpret_cast<float4*>(a.norm_out) + qo4;
            float ir = rsqrtf(tot[q] / static_cast<float>(H) + a.eps);
            #pragma unroll
            for (uint32_t e = 0u; e < 3u; ++e) {
                uint32_t h4 = t + e * nt;
                if (h4 < H4) {
                    float4 v = m[q][e], w = nw4[h4];
                    no4[h4] = make_float4(v.x * ir * w.x, v.y * ir * w.y, v.z * ir * w.z, v.w * ir * w.w);
                }
            }
        }
    }
}

struct CtrlMultiArgs {
    float* out[4];
    const float* cur[4];
    const float* msg[4];
    const float* gain[4];
    const float* forget[4];
    const float* norm_w[4];
    float* norm_out[4];
    uint32_t hidden;
    float eps;
};

extern "C" __global__ void smalltide_ctrl_prep_multi(CtrlMultiArgs a) {
    // Launched with 192 threads (H=2304) or 256 threads (H%4==0 && H<=3072): single-pass float4
    // register cache (reads src once instead of twice) + 6-8 warp reduction.
    const uint32_t side = blockIdx.x, row = blockIdx.y, it = blockIdx.z, H = a.hidden, H4 = H >> 2;
    const uint32_t nt = blockDim.x, t = threadIdx.x, wid = t >> 5, lane = t & 31u, nwarps = nt >> 5;
    const float4* src4 = reinterpret_cast<const float4*>(((side == 0u) ? a.cur[it] : a.msg[it]) + static_cast<size_t>(row) * H);
    float4* dst4 = reinterpret_cast<float4*>(a.out[it] + (static_cast<size_t>(row) * 2u + side) * H);
    float4 v[3];
    float sq = 0.0f;
    #pragma unroll
    for (uint32_t e = 0u; e < 3u; ++e) {
        uint32_t h4 = t + e * nt;
        if (h4 < H4) {
            float4 x = src4[h4];
            v[e] = x;
            sq = fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, fmaf(x.w, x.w, sq))));
        } else {
            v[e] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    __shared__ float s_w[8];
    __shared__ float inv;
    float ws = wave32_sum(sq);
    if (lane == 0u) s_w[wid] = ws;
    __syncthreads();
    if (t == 0u) {
        float acc = 0.0f;
        for (uint32_t w = 0u; w < nwarps; ++w) acc += s_w[w];
        inv = rsqrtf(acc / static_cast<float>(H) + a.eps);
    }
    __syncthreads();
    const float ir = inv;
    #pragma unroll
    for (uint32_t e = 0u; e < 3u; ++e) {
        uint32_t h4 = t + e * nt;
        if (h4 < H4) dst4[h4] = make_float4(v[e].x * ir, v[e].y * ir, v[e].z * ir, v[e].w * ir);
    }
}

extern "C" __global__ void smalltide_ctrl_apply_norm_multi(CtrlMultiArgs a) {
    // Launched with 192 threads (H=2304) or 256 threads (H%4==0 && H<=3072): float4 vectorized
    // loads/stores + 6-8 warp reduction (replaces 1024-thread scalar kernel).
    __shared__ float s_w[8];
    __shared__ float s_ir;
    const uint32_t row = blockIdx.x, it = blockIdx.y, H = a.hidden, H4 = H >> 2;
    const uint32_t nt = blockDim.x, t = threadIdx.x, wid = t >> 5, lane = t & 31u, nwarps = nt >> 5;
    const size_t ro4 = static_cast<size_t>(row) * H4;
    const float4* g4 = reinterpret_cast<const float4*>(a.gain[it]) + ro4;
    const float4* f4 = reinterpret_cast<const float4*>(a.forget[it]) + ro4;
    const float4* cur4 = reinterpret_cast<const float4*>(a.cur[it]) + ro4;
    const float4* msg4 = reinterpret_cast<const float4*>(a.msg[it]) + ro4;
    float4* out4 = reinterpret_cast<float4*>(a.out[it]) + ro4;
    float4 c[3];
    float sq = 0.0f;
    #pragma unroll
    for (uint32_t e = 0u; e < 3u; ++e) {
        uint32_t h4 = t + e * nt;
        if (h4 < H4) {
            float4 gv = g4[h4], fv = f4[h4], cv = cur4[h4], mv = msg4[h4];
            float4 o = make_float4(
                (1.0f - tanhf(fv.x)) * cv.x + tanhf(gv.x) * mv.x,
                (1.0f - tanhf(fv.y)) * cv.y + tanhf(gv.y) * mv.y,
                (1.0f - tanhf(fv.z)) * cv.z + tanhf(gv.z) * mv.z,
                (1.0f - tanhf(fv.w)) * cv.w + tanhf(gv.w) * mv.w
            );
            c[e] = o;
            out4[h4] = o;
            sq = fmaf(o.x, o.x, fmaf(o.y, o.y, fmaf(o.z, o.z, fmaf(o.w, o.w, sq))));
        } else {
            c[e] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    const float* nw = a.norm_w[it];
    if (nw == nullptr) return;
    float ws = wave32_sum(sq);
    if (lane == 0u) s_w[wid] = ws;
    __syncthreads();
    if (t == 0u) {
        float acc = 0.0f;
        for (uint32_t w = 0u; w < nwarps; ++w) acc += s_w[w];
        s_ir = rsqrtf(acc / static_cast<float>(H) + a.eps);
    }
    __syncthreads();
    const float ir = s_ir;
    const float4* nw4 = reinterpret_cast<const float4*>(nw);
    float4* no4 = reinterpret_cast<float4*>(a.norm_out[it]) + ro4;
    #pragma unroll
    for (uint32_t e = 0u; e < 3u; ++e) {
        uint32_t h4 = t + e * nt;
        if (h4 < H4) {
            float4 w = nw4[h4], o = c[e];
            no4[h4] = make_float4(o.x * ir * w.x, o.y * ir * w.y, o.z * ir * w.z, o.w * ir * w.w);
        }
    }
}

extern "C" __global__ void smalltide_moe_group_rows3(
    uint32_t* __restrict__ work, uint32_t* __restrict__ pairs, const uint32_t* __restrict__ route,
    const uint32_t* __restrict__ slot_table, uint32_t rows, __half* __restrict__ x16,
    const float* __restrict__ x, uint32_t n_x
) {
    // Packed float4 -> half2 (uint2) conversion, 4 loads in flight per thread.
    const uint32_t tid = threadIdx.x;
    const uint32_t n4 = n_x >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    uint2* x16_2 = reinterpret_cast<uint2*>(x16);
    const uint32_t step = blockDim.x * 4u;
    for (uint32_t i0 = tid; i0 < n4; i0 += step) {
        float4 fv[4];
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            uint32_t idx = i0 + j * blockDim.x;
            fv[j] = (idx < n4) ? x4[idx] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            uint32_t idx = i0 + j * blockDim.x;
            if (idx < n4) {
                __half2 h0 = __float22half2_rn(make_float2(fv[j].x, fv[j].y));
                __half2 h1 = __float22half2_rn(make_float2(fv[j].z, fv[j].w));
                x16_2[idx] = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
            }
        }
    }
    if ((n_x & 3u) != 0u && tid < (n_x & 3u)) {
        uint32_t j = (n4 << 2) + tid;
        x16[j] = __float2half_rn(x[j]);
    }
    __shared__ uint16_t s_pe[512];
    __shared__ uint32_t s_wsum[4], s_osum[4];
    __shared__ uint32_t s_tot_nw;
    const uint32_t np_total = rows * 8u;
    if (tid < np_total) s_pe[tid] = static_cast<uint16_t>(route[(tid >> 3) * 16u + (tid & 7u)]);
    if (tid + 256u < np_total) s_pe[tid + 256u] = static_cast<uint16_t>(route[((tid + 256u) >> 3) * 16u + ((tid + 256u) & 7u)]);
    __syncthreads();
    uint32_t slot = 0xFFFFFFFFu, cnt = 0u, nw = 0u;
    uint64_t hit_mask = 0ull;
    if (tid < 128u) {
        slot = slot_table[tid];
        if (slot != 0xFFFFFFFFu) {
            if (np_total <= 64u) {
                for (uint32_t q = 0u; q < np_total; ++q) {
                    if (s_pe[q] == tid) hit_mask |= (1ull << q);
                }
                cnt = static_cast<uint32_t>(__popcll(hit_mask));
            } else {
                for (uint32_t q = 0u; q < np_total; ++q) {
                    if (s_pe[q] == tid) ++cnt;
                }
            }
            nw = (cnt + 15u) >> 4;
        }
    }
    // 4-warp parallel exclusive prefix sum over the 128 experts (replaces 128-iter serial scan).
    uint32_t wi0 = 0u, off = 0u;
    if (tid < 128u) {
        const uint32_t lane = tid & 31u, wid = tid >> 5;
        uint32_t w_inc = nw, o_inc = cnt;
        #pragma unroll
        for (uint32_t d = 1u; d < 32u; d <<= 1u) {
            uint32_t w_up = __shfl_up_sync(0xFFFFFFFFu, w_inc, d);
            uint32_t o_up = __shfl_up_sync(0xFFFFFFFFu, o_inc, d);
            if (lane >= d) { w_inc += w_up; o_inc += o_up; }
        }
        if (lane == 31u) { s_wsum[wid] = w_inc; s_osum[wid] = o_inc; }
        wi0 = w_inc - nw;
        off = o_inc - cnt;
    }
    __syncthreads();
    if (tid == 0u) {
        uint32_t w0 = s_wsum[0], w1 = s_wsum[1], w2 = s_wsum[2], w3 = s_wsum[3];
        s_wsum[0] = 0u; s_wsum[1] = w0; s_wsum[2] = w0 + w1; s_wsum[3] = w0 + w1 + w2;
        s_tot_nw = w0 + w1 + w2 + w3;
        uint32_t o0 = s_osum[0], o1 = s_osum[1], o2 = s_osum[2];
        s_osum[0] = 0u; s_osum[1] = o0; s_osum[2] = o0 + o1; s_osum[3] = o0 + o1 + o2;
    }
    __syncthreads();
    if (tid < 128u && nw > 0u) {
        const uint32_t wid = tid >> 5;
        wi0 += s_wsum[wid];
        off += s_osum[wid];
        if (np_total <= 64u) {
            uint64_t m = hit_mask;
            uint32_t j = 0u;
            while (m != 0ull) {
                uint32_t q = static_cast<uint32_t>(__ffsll(static_cast<long long>(m)) - 1);
                pairs[off + j++] = q;
                m &= (m - 1ull);
            }
        } else {
            uint32_t j = 0u;
            for (uint32_t q = 0u; q < np_total; ++q) {
                if (s_pe[q] == tid) pairs[off + j++] = q;
            }
        }
        for (uint32_t ch = 0u; ch < nw; ++ch) {
            uint32_t wi = wi0 + ch;
            uint32_t c0 = ch * 16u;
            uint32_t cn = (cnt - c0 < 16u) ? (cnt - c0) : 16u;
            work[wi * 4u] = slot;
            work[wi * 4u + 1u] = off + c0;
            work[wi * 4u + 2u] = cn;
            work[wi * 4u + 3u] = 0u;
        }
    }
    uint32_t max_work = (rows <= 16u) ? (rows * 8u) : 160u;
    if (tid >= s_tot_nw && tid < max_work) {
        work[tid * 4u] = 0u; work[tid * 4u + 1u] = 0u; work[tid * 4u + 2u] = 0u; work[tid * 4u + 3u] = 0u;
    }
}

// Fused router top-8 + MoE grouping + parallel x->x16 conversion for 1 <= rows <= 8 on fully
// resident layers. Launched with grid (rows + 1, 1, 1), block 256:
//   - blocks 1..=rows each convert one row of `x` (f32 -> f16, float4 -> half2 uint2) in parallel
//   - block 0 computes top-8 for 2 rows at a time (loading bias once), writes `route`, keeps
//     top-8 ids in shared memory (zero global round-trip), builds `pairs` and `work` with a
//     uint64_t bitmask and 4-warp parallel prefix scan.
extern "C" __global__ void smalltide_router_topk8_group_rows(
    uint32_t* __restrict__ work, uint32_t* __restrict__ pairs,
    uint32_t* __restrict__ route, const float* __restrict__ logits, const float* __restrict__ bias,
    float route_scale, uint32_t row_stride_words,
    const uint32_t* __restrict__ slot_table, uint32_t rows,
    __half* __restrict__ x16, const float* __restrict__ x, uint32_t hidden
) {
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x > 0u) {
        const uint32_t r = blockIdx.x - 1u;
        if (r >= rows) return;
        const uint32_t h4 = hidden >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * hidden);
        uint2* dst2 = reinterpret_cast<uint2*>(x16 + static_cast<size_t>(r) * hidden);
        for (uint32_t i = tid; i < h4; i += blockDim.x) {
            float4 fv = x4[i];
            __half2 h0 = __float22half2_rn(make_float2(fv.x, fv.y));
            __half2 h1 = __float22half2_rn(make_float2(fv.z, fv.w));
            dst2[i] = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
        }
        return;
    }
    __shared__ float s_sel[4][128];
    __shared__ float s_score[4][128];
    __shared__ uint16_t s_pe[512];
    __shared__ uint32_t s_mask_lo[128];
    __shared__ uint32_t s_mask_hi[128];
    __shared__ uint32_t s_wsum[4], s_osum[4];
    __shared__ uint32_t s_tot_nw;
    const uint32_t np_total = rows * 8u;
    const bool use_bitmask = (np_total <= 64u);
    if (use_bitmask && tid < 128u) {
        s_mask_lo[tid] = 0u;
        s_mask_hi[tid] = 0u;
    }
    if (rows <= 8u && blockDim.x == 256u) {
        // Fast warp-per-row register top-8 over 128 experts (8 warps = 8 rows simultaneously,
        // ZERO O(128x128) SMEM loop, ZERO __syncthreads() during top-8!).
        __syncthreads();
        const uint32_t wid = tid >> 5;
        const uint32_t lane = tid & 31u;
        if (wid < rows) {
            const float* row_lg = logits + static_cast<size_t>(wid) * 128u;
            float sc[4], sel[4];
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                uint32_t e = lane + j * 32u;
                float s_val = 1.0f / (1.0f + expf(-__ldg(row_lg + e)));
                sc[j] = s_val;
                sel[j] = s_val + ((bias != nullptr) ? __ldg(bias + e) : 0.0f);
            }
            uint32_t top_id[8];
            float top_sc[8];
            float sum = 0.0f;
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                float bv = -1e30f;
                uint32_t bi = 0xFFFFFFFFu;
                float bs = 0.0f;
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    uint32_t e = lane + j * 32u;
                    if (sel[j] > bv || (sel[j] == bv && e < bi)) {
                        bv = sel[j];
                        bi = e;
                        bs = sc[j];
                    }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                    uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                    float os = __shfl_xor_sync(0xFFFFFFFFu, bs, off);
                    if (ov > bv || (ov == bv && oi < bi)) {
                        bv = ov;
                        bi = oi;
                        bs = os;
                    }
                }
                if (lane == 0u) {
                    top_id[k] = bi;
                    top_sc[k] = bs;
                    sum += bs;
                    uint32_t q_idx = wid * 8u + k;
                    if (q_idx < 32u) atomicOr(&s_mask_lo[bi], 1u << q_idx);
                    else atomicOr(&s_mask_hi[bi], 1u << (q_idx - 32u));
                }
                if ((bi & 31u) == lane) {
                    uint32_t jj = bi >> 5;
                    if (jj == 0u) sel[0] = -1e30f;
                    else if (jj == 1u) sel[1] = -1e30f;
                    else if (jj == 2u) sel[2] = -1e30f;
                    else sel[3] = -1e30f;
                }
            }
            if (lane == 0u) {
                float f = route_scale / (sum + 1e-20f);
                uint32_t* rp = route + static_cast<size_t>(wid) * row_stride_words;
                #pragma unroll
                for (uint32_t k = 0u; k < 8u; ++k) {
                    rp[k] = top_id[k];
                    rp[8u + k] = __float_as_uint(top_sc[k] * f);
                }
            }
        }
        __syncthreads();
    } else {
        const uint32_t slot_id = tid >> 7; // 0..3 (512 threads = 4 rows processed simultaneously!)
        const uint32_t e = tid & 127u;
        const float my_bias = (bias != nullptr) ? bias[e] : 0.0f;
        for (uint32_t r0 = 0u; r0 < rows; r0 += 4u) {
            const uint32_t r = r0 + slot_id;
            if (r < rows) {
                float lg = logits[static_cast<size_t>(r) * 128u + e];
                float sc = 1.0f / (1.0f + expf(-lg));
                s_score[slot_id][e] = sc;
                s_sel[slot_id][e] = sc + my_bias;
            }
            __syncthreads();
            if (r < rows) {
                float mine = s_sel[slot_id][e];
                uint32_t rank = 0u;
                #pragma unroll 8
                for (uint32_t j = 0u; j < 128u; ++j) {
                    float o = s_sel[slot_id][j];
                    rank += (o > mine || (o == mine && j < e)) ? 1u : 0u;
                }
                if (rank < 8u) {
                    uint32_t q_idx = r * 8u + rank;
                    s_pe[q_idx] = static_cast<uint16_t>(e);
                    if (use_bitmask) {
                        if (q_idx < 32u) atomicOr(&s_mask_lo[e], 1u << q_idx);
                        else atomicOr(&s_mask_hi[e], 1u << (q_idx - 32u));
                    }
                }
            }
            __syncthreads();
            if (tid < 4u) {
                uint32_t rw = r0 + tid;
                if (rw < rows) {
                    float sum = 0.0f;
                    #pragma unroll
                    for (uint32_t k = 0u; k < 8u; ++k) sum += s_score[tid][s_pe[rw * 8u + k]];
                    float f = route_scale / (sum + 1e-20f);
                    uint32_t* rp = route + static_cast<size_t>(rw) * row_stride_words;
                    #pragma unroll
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        uint32_t id = s_pe[rw * 8u + k];
                        rp[k] = id;
                        rp[8u + k] = __float_as_uint(s_score[tid][id] * f);
                    }
                }
            }
            if (r0 + 4u < rows) __syncthreads();
        }
    }
    uint32_t slot = 0xFFFFFFFFu, cnt = 0u, nw = 0u;
    uint64_t hit_mask = 0ull;
    if (tid < 128u) {
        slot = slot_table[tid];
        if (slot != 0xFFFFFFFFu) {
            if (use_bitmask) {
                hit_mask = static_cast<uint64_t>(s_mask_lo[tid]) | (static_cast<uint64_t>(s_mask_hi[tid]) << 32u);
                cnt = static_cast<uint32_t>(__popcll(hit_mask));
            } else {
                for (uint32_t q = 0u; q < np_total; ++q) {
                    if (s_pe[q] == tid) ++cnt;
                }
            }
            nw = (cnt + 15u) >> 4;
        }
    }
    uint32_t wi0 = 0u, off = 0u;
    if (tid < 128u) {
        const uint32_t lane = tid & 31u, wid = tid >> 5;
        uint32_t w_inc = nw, o_inc = cnt;
        #pragma unroll
        for (uint32_t d = 1u; d < 32u; d <<= 1u) {
            uint32_t w_up = __shfl_up_sync(0xFFFFFFFFu, w_inc, d);
            uint32_t o_up = __shfl_up_sync(0xFFFFFFFFu, o_inc, d);
            if (lane >= d) { w_inc += w_up; o_inc += o_up; }
        }
        if (lane == 31u) { s_wsum[wid] = w_inc; s_osum[wid] = o_inc; }
        wi0 = w_inc - nw;
        off = o_inc - cnt;
    }
    __syncthreads();
    if (tid == 0u) {
        uint32_t w0 = s_wsum[0], w1 = s_wsum[1], w2 = s_wsum[2], w3 = s_wsum[3];
        s_wsum[0] = 0u; s_wsum[1] = w0; s_wsum[2] = w0 + w1; s_wsum[3] = w0 + w1 + w2;
        s_tot_nw = w0 + w1 + w2 + w3;
        uint32_t o0 = s_osum[0], o1 = s_osum[1], o2 = s_osum[2];
        s_osum[0] = 0u; s_osum[1] = o0; s_osum[2] = o0 + o1; s_osum[3] = o0 + o1 + o2;
    }
    __syncthreads();
    if (tid < 128u && nw > 0u) {
        const uint32_t wid = tid >> 5;
        wi0 += s_wsum[wid];
        off += s_osum[wid];
        if (np_total <= 64u) {
            uint64_t m = hit_mask;
            uint32_t j = 0u;
            while (m != 0ull) {
                uint32_t q = static_cast<uint32_t>(__ffsll(static_cast<long long>(m)) - 1);
                pairs[off + j++] = q;
                m &= (m - 1ull);
            }
        } else {
            uint32_t j = 0u;
            for (uint32_t q = 0u; q < np_total; ++q) {
                if (s_pe[q] == tid) pairs[off + j++] = q;
            }
        }
        for (uint32_t ch = 0u; ch < nw; ++ch) {
            uint32_t wi = wi0 + ch;
            uint32_t c0 = ch * 16u;
            uint32_t cn = (cnt - c0 < 16u) ? (cnt - c0) : 16u;
            work[wi * 4u] = slot;
            work[wi * 4u + 1u] = off + c0;
            work[wi * 4u + 2u] = cn;
            work[wi * 4u + 3u] = 0u;
        }
    }
    const uint32_t max_work = (rows <= 16u) ? (rows * 8u) : 160u;
    if (tid >= s_tot_nw && tid < max_work) {
        work[tid * 4u] = 0u; work[tid * 4u + 1u] = 0u; work[tid * 4u + 2u] = 0u; work[tid * 4u + 3u] = 0u;
    }
}

// Batched multi-lane post-attention sconv (static weights, no dyn taps, up to 8 lanes in 1 launch).
// Grid (ceil((dim / 4) / 64), 1, n_slices), block 64.
struct SconvMultiArgs {
    const float* weight;
    float* out[8];
    float* state[8];
    const float* x[8];
    float* hist[8];
    uint32_t rows[8];
    uint32_t dim;
    uint32_t n_slices;
};

extern "C" __global__ void smalltide_sconv_k4_rows_multi(SconvMultiArgs a) {
    const uint32_t si = blockIdx.z;
    if (si >= a.n_slices) return;
    const uint32_t c4 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t dim4 = a.dim >> 2;
    if (c4 >= dim4) return;
    const uint32_t m_rows = a.rows[si];
    if (m_rows == 0u) return;
    const float4* st4 = reinterpret_cast<const float4*>(a.state[si]);
    const float4* x4 = reinterpret_cast<const float4*>(a.x[si]);
    float4* out4 = reinterpret_cast<float4*>(a.out[si]);
    float4* hist4 = reinterpret_cast<float4*>(a.hist[si]);
    float4 s0 = st4[c4], s1 = st4[dim4 + c4], s2 = st4[2u * dim4 + c4];
    const float4 o1 = s1, o2 = s2;
    if (hist4 != nullptr) {
        hist4[c4] = s0; hist4[dim4 + c4] = s1; hist4[2u * dim4 + c4] = s2;
    }
    const float4* wp = reinterpret_cast<const float4*>(a.weight) + (c4 << 2);
    const float4 w0 = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3];
    const float k = 0.4472135954999579f;
    for (uint32_t t = 0u; t < m_rows; ++t) {
        float4 cur = x4[static_cast<size_t>(t) * dim4 + c4];
        if (hist4 != nullptr) hist4[static_cast<size_t>(3u + t) * dim4 + c4] = cur;
        float y0 = (cur.x + fmaf(s0.x, w0.x, fmaf(s1.x, w0.y, fmaf(s2.x, w0.z, cur.x * w0.w)))) * k;
        float y1 = (cur.y + fmaf(s0.y, w1.x, fmaf(s1.y, w1.y, fmaf(s2.y, w1.z, cur.y * w1.w)))) * k;
        float y2 = (cur.z + fmaf(s0.z, w2.x, fmaf(s1.z, w2.y, fmaf(s2.z, w2.z, cur.z * w2.w)))) * k;
        float y3 = (cur.w + fmaf(s0.w, w3.x, fmaf(s1.w, w3.y, fmaf(s2.w, w3.z, cur.w * w3.w)))) * k;
        out4[static_cast<size_t>(t) * dim4 + c4] = make_float4(y0, y1, y2, y3);
        s0 = s1; s1 = s2; s2 = cur;
    }
    float4 n0, n1, n2;
    if (m_rows >= 3u) {
        n0 = x4[static_cast<size_t>(m_rows - 3u) * dim4 + c4];
        n1 = x4[static_cast<size_t>(m_rows - 2u) * dim4 + c4];
        n2 = x4[static_cast<size_t>(m_rows - 1u) * dim4 + c4];
    } else if (m_rows == 2u) {
        n0 = o2; n1 = x4[c4]; n2 = x4[dim4 + c4];
    } else {
        n0 = o1; n1 = o2; n2 = x4[c4];
    }
    float4* st4_mut = reinterpret_cast<float4*>(a.state[si]);
    st4_mut[c4] = n0; st4_mut[dim4 + c4] = n1; st4_mut[2u * dim4 + c4] = n2;
}

// Batched multi-lane MoE epilogue (weighted sum + MLP sconv + residual, up to 8 lanes in 1 launch).
// Vectorized float4 across channels. Grid (ceil((hidden / 4) / 64), 1, n_slices), block 64.
struct MoePostMultiArgs {
    const uint32_t* slot_table;
    const float* weight;
    float* cur[8];
    const float* ffn_inp[8];
    const float* tmp[8];
    const uint32_t* route[8];
    float* state[8];
    float* hist[8];
    uint32_t rows[8];
    uint32_t hidden;
    uint32_t n_slices;
};

extern "C" __global__ void smalltide_moe_post_sconv_rows_multi(MoePostMultiArgs a) {
    const uint32_t si = blockIdx.z;
    if (si >= a.n_slices) return;
    const uint32_t c4 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t h4 = a.hidden >> 2;
    if (c4 >= h4) return;
    const uint32_t rows = a.rows[si];
    if (rows == 0u) return;
    float4* st4 = reinterpret_cast<float4*>(a.state[si]);
    float4* hist4 = reinterpret_cast<float4*>(a.hist[si]);
    float4* cur4 = reinterpret_cast<float4*>(a.cur[si]);
    const float4* ffn4 = reinterpret_cast<const float4*>(a.ffn_inp[si]);
    const float4* tmp4 = reinterpret_cast<const float4*>(a.tmp[si]);
    const uint32_t* rt_base = a.route[si];
    float4 s0 = st4[c4], s1 = st4[h4 + c4], s2 = st4[2u * h4 + c4];
    if (hist4 != nullptr) { hist4[c4] = s0; hist4[h4 + c4] = s1; hist4[2u * h4 + c4] = s2; }
    const float4* wp = reinterpret_cast<const float4*>(a.weight) + (c4 << 2);
    const float4 w0 = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3];
    const float scale_k = 0.4472135954999579f;
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint32_t* ids = rt_base + r * 16u;
        const float* wts = reinterpret_cast<const float*>(rt_base + r * 16u + 8u);
        float tot = 0.0f, ex = 0.0f;
        bool valid[8];
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            tot += wts[k];
            valid[k] = (a.slot_table[ids[k]] != 0xFFFFFFFFu);
            if (valid[k]) ex += wts[k];
        }
        float renorm = (ex > 1e-8f) ? (tot / ex) : 0.0f;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            if (valid[k]) {
                float wk = wts[k] * renorm;
                float4 tv = tmp4[(static_cast<size_t>(r) * 8u + k) * h4 + c4];
                acc.x = fmaf(wk, tv.x, acc.x); acc.y = fmaf(wk, tv.y, acc.y);
                acc.z = fmaf(wk, tv.z, acc.z); acc.w = fmaf(wk, tv.w, acc.w);
            }
        }
        if (hist4 != nullptr) hist4[static_cast<size_t>(3u + r) * h4 + c4] = acc;
        float y0 = (acc.x + fmaf(s0.x, w0.x, fmaf(s1.x, w0.y, fmaf(s2.x, w0.z, acc.x * w0.w)))) * scale_k;
        float y1 = (acc.y + fmaf(s0.y, w1.x, fmaf(s1.y, w1.y, fmaf(s2.y, w1.z, acc.y * w1.w)))) * scale_k;
        float y2 = (acc.z + fmaf(s0.z, w2.x, fmaf(s1.z, w2.y, fmaf(s2.z, w2.z, acc.z * w2.w)))) * scale_k;
        float y3 = (acc.w + fmaf(s0.w, w3.x, fmaf(s1.w, w3.y, fmaf(s2.w, w3.z, acc.w * w3.w)))) * scale_k;
        float4 fi = ffn4[static_cast<size_t>(r) * h4 + c4];
        cur4[static_cast<size_t>(r) * h4 + c4] = make_float4(fi.x + y0, fi.y + y1, fi.z + y2, fi.w + y3);
        s0 = s1; s1 = s2; s2 = acc;
    }
    st4[c4] = s0; st4[h4 + c4] = s1; st4[2u * h4 + c4] = s2;
}

// =================================================================================================
// Inkling-2-Mini Graph-Captured Mapped Doorbell (Zero-PCIe fast-skip + Overlapped In-Place LRU DMA)
// =================================================================================================
struct Ink2DoorbellSlot {
    uint32_t req_seq;
    uint32_t ack_seq;
    uint32_t phys_layer;
    uint32_t miss_count;
    uint32_t active[4];
    uint32_t miss_ids[64];
    uint32_t new_slots[64];
    uint32_t evict_ids[64];
    uint32_t evict_layers[64];
    uint32_t ring_flags[8];
};
static_assert(sizeof(Ink2DoorbellSlot) == 1088, "Ink2DoorbellSlot size mismatch");

// Grid: (rows + 1, 1, 1), Block: 256 (`rows <= 8`, 128 experts).
extern "C" __global__ void smalltide_inkling2_router_doorbell_group_128(
    uint32_t* __restrict__ work, uint32_t* __restrict__ pairs,
    uint32_t* __restrict__ route, const float* __restrict__ logits, const float* __restrict__ bias,
    float route_scale, uint32_t row_stride_words,
    const uint32_t* __restrict__ slot_table, uint32_t rows,
    __half* __restrict__ x16, const float* __restrict__ x, uint32_t hidden,
    uint8_t* __restrict__ doorbell_base,
    uint32_t* __restrict__ d_mc_vram,
    uint32_t* __restrict__ d_seq_vram,
    uint32_t logical_layer,
    uint32_t phys_layer
) {
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x > 0u) {
        const uint32_t r = blockIdx.x - 1u;
        if (r >= rows) return;
        const uint32_t h4 = hidden >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * hidden);
        uint2* dst2 = reinterpret_cast<uint2*>(x16 + static_cast<size_t>(r) * hidden);
        for (uint32_t i = tid; i < h4; i += blockDim.x) {
            float4 fv = x4[i];
            __half2 h0 = __float22half2_rn(make_float2(fv.x, fv.y));
            __half2 h1 = __float22half2_rn(make_float2(fv.z, fv.w));
            dst2[i] = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
        }
        return;
    }

    __shared__ uint32_t s_mask_lo[128];
    __shared__ uint32_t s_mask_hi[128];
    __shared__ uint32_t s_active[4];
    __shared__ uint32_t s_miss_ids[64];
    __shared__ uint32_t s_mc;
    __shared__ uint32_t s_wsum[4], s_osum[4], s_tot_nw;

    if (tid < 128u) {
        s_mask_lo[tid] = 0u;
        s_mask_hi[tid] = 0u;
    }
    if (tid < 4u) s_active[tid] = 0u;
    if (tid == 0u) s_mc = 0u;
    __syncthreads();

    // 1. Warp-per-row register top-8 over 128 experts (`rows <= 8`, 8 warps simultaneously).
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (wid < rows) {
        const float* row_lg = logits + static_cast<size_t>(wid) * 128u;
        float sc[4], sel[4];
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            uint32_t e = lane + j * 32u;
            float s_val = 1.0f / (1.0f + expf(-__ldg(row_lg + e)));
            sc[j] = s_val;
            sel[j] = s_val + ((bias != nullptr) ? __ldg(bias + e) : 0.0f);
        }
        uint32_t top_id[8];
        float top_sc[8];
        float sum = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            float bv = -1e30f;
            uint32_t bi = 0xFFFFFFFFu;
            float bs = 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                uint32_t e = lane + j * 32u;
                if (sel[j] > bv || (sel[j] == bv && e < bi)) {
                    bv = sel[j]; bi = e; bs = sc[j];
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                float os = __shfl_xor_sync(0xFFFFFFFFu, bs, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov; bi = oi; bs = os;
                }
            }
            if (lane == 0u) {
                top_id[k] = bi;
                top_sc[k] = bs;
                sum += bs;
                uint32_t q_idx = wid * 8u + k;
                if (q_idx < 32u) atomicOr(&s_mask_lo[bi], 1u << q_idx);
                else atomicOr(&s_mask_hi[bi], 1u << (q_idx - 32u));
            }
            if ((bi & 31u) == lane) {
                uint32_t jj = bi >> 5;
                if (jj == 0u) sel[0] = -1e30f;
                else if (jj == 1u) sel[1] = -1e30f;
                else if (jj == 2u) sel[2] = -1e30f;
                else sel[3] = -1e30f;
            }
        }
        if (lane == 0u) {
            float f = route_scale / (sum + 1e-20f);
            uint32_t* rp = route + static_cast<size_t>(wid) * row_stride_words;
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                rp[k] = top_id[k];
                rp[8u + k] = __float_as_uint(top_sc[k] * f);
            }
        }
    }
    __syncthreads();

    // 2. Partition routed experts into VRAM-resident Pass-1 hits vs misses (ring doorbell if mc > 0).
    uint32_t slot = 0xFFFFFFFFu, cnt = 0u, nw = 0u;
    uint64_t hit_mask = 0ull;
    if (tid < 128u) {
        hit_mask = static_cast<uint64_t>(s_mask_lo[tid]) | (static_cast<uint64_t>(s_mask_hi[tid]) << 32u);
        if (hit_mask != 0ull) {
            atomicOr(&s_active[tid >> 5], 1u << (tid & 31u));
            slot = slot_table[tid];
            if (slot != 0xFFFFFFFFu) {
                cnt = static_cast<uint32_t>(__popcll(hit_mask));
                nw = (cnt + 15u) >> 4;
            } else {
                uint32_t mi = atomicAdd(&s_mc, 1u);
                if (mi < 64u) s_miss_ids[mi] = tid;
            }
        }
    }
    uint32_t wi0 = 0u, off = 0u;
    if (tid < 128u) {
        uint32_t w_inc = nw, o_inc = cnt;
        #pragma unroll
        for (uint32_t d = 1u; d < 32u; d <<= 1u) {
            uint32_t w_up = __shfl_up_sync(0xFFFFFFFFu, w_inc, d);
            uint32_t o_up = __shfl_up_sync(0xFFFFFFFFu, o_inc, d);
            if (lane >= d) { w_inc += w_up; o_inc += o_up; }
        }
        if (lane == 31u) { s_wsum[wid] = w_inc; s_osum[wid] = o_inc; }
        wi0 = w_inc - nw;
        off = o_inc - cnt;
    }
    __syncthreads();

    // Ring host-mapped doorbell ONLY when mc > 0 (zero PCIe traffic on hit-only layers!).
    const uint32_t mc = (s_mc <= 64u) ? s_mc : 64u;
    if (tid == 0u) {
        d_mc_vram[logical_layer] = mc;
        uint32_t w0 = s_wsum[0], w1 = s_wsum[1], w2 = s_wsum[2], w3 = s_wsum[3];
        s_wsum[0] = 0u; s_wsum[1] = w0; s_wsum[2] = w0 + w1; s_wsum[3] = w0 + w1 + w2;
        s_tot_nw = w0 + w1 + w2 + w3;
        uint32_t o0 = s_osum[0], o1 = s_osum[1], o2 = s_osum[2];
        s_osum[0] = 0u; s_osum[1] = o0; s_osum[2] = o0 + o1; s_osum[3] = o0 + o1 + o2;
    }
    if (mc > 0u) {
        Ink2DoorbellSlot* db = reinterpret_cast<Ink2DoorbellSlot*>(doorbell_base) + logical_layer;
        if (tid < mc) db->miss_ids[tid] = s_miss_ids[tid];
        if (tid < 4u) db->active[tid] = s_active[tid];
        if (tid == 0u) {
            db->phys_layer = phys_layer;
            db->miss_count = mc;
        }
    }
    __syncthreads();
    if (mc > 0u && tid == 0u) {
        Ink2DoorbellSlot* db = reinterpret_cast<Ink2DoorbellSlot*>(doorbell_base) + logical_layer;
        __threadfence_system();
        uint32_t next_seq = d_seq_vram[logical_layer] + 1u;
        d_seq_vram[logical_layer] = next_seq;
        volatile uint32_t* p_req = &db->req_seq;
        *p_req = next_seq;
        __threadfence_system();
    }

    if (tid < 128u && nw > 0u) {
        wi0 += s_wsum[wid];
        off += s_osum[wid];
        uint64_t m = hit_mask;
        uint32_t j = 0u;
        while (m != 0ull) {
            uint32_t q = static_cast<uint32_t>(__ffsll(static_cast<long long>(m)) - 1);
            pairs[off + j++] = q;
            m &= (m - 1ull);
        }
        for (uint32_t ch = 0u; ch < nw; ++ch) {
            uint32_t wi = wi0 + ch;
            uint32_t c0 = ch * 16u;
            uint32_t cn = (cnt - c0 < 16u) ? (cnt - c0) : 16u;
            work[wi * 4u] = slot;
            work[wi * 4u + 1u] = off + c0;
            work[wi * 4u + 2u] = cn;
            work[wi * 4u + 3u] = 0u;
        }
    }
    const uint32_t max_work = rows * 8u;
    if (tid >= s_tot_nw && tid < max_work) {
        work[tid * 4u] = 0u; work[tid * 4u + 1u] = 0u; work[tid * 4u + 2u] = 0u; work[tid * 4u + 3u] = 0u;
    }
}

// Grid: (1, 1, 1), Block: 128.
// Zero-PCIe fast-skip when d_mc_vram[il] == 0; otherwise waits for ack_seq, patches full_slot_table
// + merged_st, and builds Pass-2 work2/pairs2 ONLY for the newly-DMA'd missed experts.
extern "C" __global__ void smalltide_inkling2_doorbell_wait_group_128(
    uint32_t* __restrict__ work2, uint32_t* __restrict__ pairs2,
    const uint32_t* __restrict__ route, uint32_t row_stride_words,
    uint32_t* __restrict__ full_slot_table, uint32_t* __restrict__ merged_st,
    uint32_t rows,
    uint8_t* __restrict__ doorbell_base,
    const uint32_t* __restrict__ d_mc_vram,
    const uint32_t* __restrict__ d_seq_vram,
    uint32_t logical_layer,
    uint32_t phys_layer,
    uint32_t max_work2
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    __shared__ uint32_t s_mc;
    if (tid == 0u) s_mc = d_mc_vram[logical_layer];
    __syncthreads();
    const uint32_t mc = s_mc;
    uint32_t* layer_st = full_slot_table + static_cast<size_t>(phys_layer) * 128u;
    const uint32_t old_slot = layer_st[tid];

    // Fast path: 0 misses -> zero PCIe reads, copy 512B slot_table -> merged_st, zero work2, return!
    if (mc == 0u) {
        merged_st[tid] = old_slot;
        if (tid < max_work2) {
            work2[tid * 4u] = 0u; work2[tid * 4u + 1u] = 0u; work2[tid * 4u + 2u] = 0u; work2[tid * 4u + 3u] = 0u;
        }
        return;
    }

    Ink2DoorbellSlot* db = reinterpret_cast<Ink2DoorbellSlot*>(doorbell_base) + logical_layer;
    if (tid == 0u) {
        const uint32_t target_seq = d_seq_vram[logical_layer];
        volatile const uint32_t* p_ack = &db->ack_seq;
        while (*p_ack != target_seq) {
            #if __CUDA_ARCH__ >= 700
            __nanosleep(64);
            #endif
        }
        __threadfence_system();
    }
    __syncthreads();

    __shared__ uint32_t s_new_st[128];
    __shared__ uint32_t s_mask_lo[128];
    __shared__ uint32_t s_mask_hi[128];
    __shared__ uint32_t s_wsum[4], s_osum[4], s_tot_nw;
    s_new_st[tid] = 0xFFFFFFFFu;
    s_mask_lo[tid] = 0u;
    s_mask_hi[tid] = 0u;
    __syncthreads();

    // Pass A: clear evicted victims in full_slot_table, record newly-loaded slots in s_new_st.
    if (tid < mc) {
        uint32_t e = db->miss_ids[tid];
        uint32_t ns = db->new_slots[tid];
        uint32_t ev_e = db->evict_ids[tid];
        uint32_t ev_l = db->evict_layers[tid];
        if (ev_e < 128u) {
            full_slot_table[static_cast<size_t>(ev_l) * 128u + ev_e] = 0xFFFFFFFFu;
        }
        if (e < 128u && ns != 0xFFFFFFFFu) {
            s_new_st[e] = ns;
        }
    }
    __syncthreads();

    // Pass B: publish permanent in-place LRU admissions into layer_st (after evictions finished).
    if (tid < mc) {
        uint32_t e = db->miss_ids[tid];
        uint32_t ns = db->new_slots[tid];
        uint32_t is_ring = (db->ring_flags[tid >> 5] >> (tid & 31u)) & 1u;
        if (e < 128u && ns != 0xFFFFFFFFu && is_ring == 0u) {
            layer_st[e] = ns;
        }
    }
    __syncthreads();

    const uint32_t ns_mine = s_new_st[tid];
    merged_st[tid] = (ns_mine != 0xFFFFFFFFu) ? ns_mine : old_slot;

    // Build Pass-2 work2/pairs2 ONLY for newly-loaded experts (`s_new_st[e] != 0xFFFFFFFF`).
    const uint32_t np_total = rows * 8u;
    if (tid < np_total) {
        uint32_t r = tid >> 3;
        uint32_t k = tid & 7u;
        uint32_t e = route[static_cast<size_t>(r) * row_stride_words + k];
        if (e < 128u && s_new_st[e] != 0xFFFFFFFFu) {
            if (tid < 32u) atomicOr(&s_mask_lo[e], 1u << tid);
            else atomicOr(&s_mask_hi[e], 1u << (tid - 32u));
        }
    }
    __syncthreads();

    uint64_t hit_mask = static_cast<uint64_t>(s_mask_lo[tid]) | (static_cast<uint64_t>(s_mask_hi[tid]) << 32u);
    uint32_t cnt = (ns_mine != 0xFFFFFFFFu) ? static_cast<uint32_t>(__popcll(hit_mask)) : 0u;
    uint32_t nw = (cnt + 15u) >> 4;
    uint32_t w_inc = nw, o_inc = cnt;
    #pragma unroll
    for (uint32_t d = 1u; d < 32u; d <<= 1u) {
        uint32_t w_up = __shfl_up_sync(0xFFFFFFFFu, w_inc, d);
        uint32_t o_up = __shfl_up_sync(0xFFFFFFFFu, o_inc, d);
        if (lane >= d) { w_inc += w_up; o_inc += o_up; }
    }
    if (lane == 31u) { s_wsum[wid] = w_inc; s_osum[wid] = o_inc; }
    uint32_t wi0 = w_inc - nw;
    uint32_t off = o_inc - cnt;
    __syncthreads();
    if (tid == 0u) {
        uint32_t w0 = s_wsum[0], w1 = s_wsum[1], w2 = s_wsum[2], w3 = s_wsum[3];
        s_wsum[0] = 0u; s_wsum[1] = w0; s_wsum[2] = w0 + w1; s_wsum[3] = w0 + w1 + w2;
        s_tot_nw = w0 + w1 + w2 + w3;
        uint32_t o0 = s_osum[0], o1 = s_osum[1], o2 = s_osum[2];
        s_osum[0] = 0u; s_osum[1] = o0; s_osum[2] = o0 + o1; s_osum[3] = o0 + o1 + o2;
    }
    __syncthreads();
    if (nw > 0u) {
        wi0 += s_wsum[wid];
        off += s_osum[wid];
        uint64_t m = hit_mask;
        uint32_t j = 0u;
        while (m != 0ull) {
            uint32_t q = static_cast<uint32_t>(__ffsll(static_cast<long long>(m)) - 1);
            pairs2[off + j++] = q;
            m &= (m - 1ull);
        }
        for (uint32_t ch = 0u; ch < nw; ++ch) {
            uint32_t wi = wi0 + ch;
            if (wi < max_work2) {
                uint32_t c0 = ch * 16u;
                uint32_t cn = (cnt - c0 < 16u) ? (cnt - c0) : 16u;
                work2[wi * 4u] = ns_mine;
                work2[wi * 4u + 1u] = off + c0;
                work2[wi * 4u + 2u] = cn;
                work2[wi * 4u + 3u] = 0u;
            }
        }
    }
    if (tid >= s_tot_nw && tid < max_work2) {
        work2[tid * 4u] = 0u; work2[tid * 4u + 1u] = 0u; work2[tid * 4u + 2u] = 0u; work2[tid * 4u + 3u] = 0u;
    }
}
