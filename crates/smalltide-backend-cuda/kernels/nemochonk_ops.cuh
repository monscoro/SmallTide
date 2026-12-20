// SmallTide CUDA (sm_80..sm_121) Mistral 5 Nano / Flash (NemoChonk) Kernels.
// Warp/Wave32 reductions and Tensor Core tiles for the CUDA backend.

#pragma once

#include "cuda_compat.cuh"

// ---------------------------------------------------------------------------
// Helpers: Paged KV (page size 64), Clamped ReLU^2, Coherent System Atomics, Sortable FP32 Radix Key
// ---------------------------------------------------------------------------
#define NC_KV_PAGE_POS 64u
#define NC_DOORBELL_LAYER_STRIDE 267328ull

__device__ __forceinline__ uint32_t nc_kv_phys(const uint32_t* __restrict__ page_table, uint32_t pos) {
    return (page_table != nullptr)
        ? ((page_table[pos >> 6u] << 6u) | (pos & 63u))
        : pos;
}

__device__ __forceinline__ float nc_clamped_relu2(float v, float clamp_scale) {
    if (v <= 0.0f) return 0.0f;
    float c = clamp_scale * tanhf(v / clamp_scale);
    return c * c;
}

__device__ __forceinline__ float nc_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float nc_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ uint32_t nc_float_to_asc_u32(float f) {
    uint32_t b = __float_as_uint(f);
    if ((b & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
    if (f == 0.0f) return 0x80000000u;
    uint32_t mask = (b & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return b ^ mask;
}

__device__ __forceinline__ uint64_t nc_ld_acquire_sys_u64(const uint64_t* ptr) {
#if __CUDA_ARCH__ >= 700
    uint64_t v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(ptr) : "memory");
    return v;
#else
    uint64_t v = *reinterpret_cast<const volatile uint64_t*>(ptr);
    __threadfence_system();
    return v;
#endif
}

__device__ __forceinline__ void nc_st_release_sys_u64(uint64_t* ptr, uint64_t val) {
#if __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory");
#else
    __threadfence_system();
    *reinterpret_cast<volatile uint64_t*>(ptr) = val;
    __threadfence_system();
#endif
}

__device__ __forceinline__ void nc_e2m1x8_to_f16x2_unscaled(
    uint32_t w32,
    uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3
) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_SPECIFIC__)
    asm("{ .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
        : "=r"(p0), "=r"(p1), "=r"(p2), "=r"(p3) : "r"(w32));
#else
    auto dec4 = [&](uint16_t w16, uint32_t& o0, uint32_t& o1) {
        const uint32_t LUT_LO = 0x3C383000u, LUT_HI = 0x4C484440u;
        uint32_t n0 = w16 & 0xFu;
        uint32_t n1 = (w16 >> 4) & 0xFu;
        uint32_t n2 = (w16 >> 8) & 0xFu;
        uint32_t n3 = (w16 >> 12) & 0xFu;
        uint32_t sel = (n0 & 7u) | ((n1 & 7u) << 4) | ((n2 & 7u) << 8) | ((n3 & 7u) << 12);
        uint32_t signs = ((n0 & 8u) << 4) | ((n1 & 8u) << 12) | ((n2 & 8u) << 20) | ((n3 & 8u) << 28);
        uint32_t fp8x4 = __byte_perm(LUT_LO, LUT_HI, sel) | signs;
        o0 = decode_fp8x2_half2_bits(static_cast<uint16_t>(fp8x4 & 0xFFFFu));
        o1 = decode_fp8x2_half2_bits(static_cast<uint16_t>(fp8x4 >> 16));
    };
    dec4(static_cast<uint16_t>(w32 & 0xFFFFu), p0, p1);
    dec4(static_cast<uint16_t>(w32 >> 16), p2, p3);
#endif
}

__device__ __forceinline__ float nc_wave32_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ void nc_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
}

__device__ __forceinline__ void nc_ldmatrix_x2_trans(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr)
    );
}

__device__ __forceinline__ float nc_block256_sum(float v, float* s_warp) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    uint32_t n_warps = blockDim.x >> 5;
    v = wave32_sum(v);
    if (lane == 0u) s_warp[wid] = v;
    __syncthreads();
    // Every warp reduces all `n_warps` partials in registers -> eliminates the 2nd `__syncthreads()`!
    float w = (lane < n_warps) ? s_warp[lane] : 0.0f;
    return wave32_sum(w);
}

// ---------------------------------------------------------------------------
// 1. 3-Stream Wide Residual
// ---------------------------------------------------------------------------

// Grid: (rows, 1, 1), Block: 256.
// Reads `streams [rows, 3, hidden]`, mixes with `alpha[0..2]`, and optionally applies 1-centered RMSNorm.
extern "C" __global__ void smalltide_nemochonk_wide_read_rmsnorm_f32(
    float* __restrict__ out,
    const float* __restrict__ streams,
    float a0,
    float a1,
    float a2,
    const float* __restrict__ norm_w,
    uint32_t rows,
    uint32_t hidden,
    float eps
) {
    uint32_t r = blockIdx.x;
    if (r >= rows) return;
    uint32_t tid = threadIdx.x;

    const float* s0 = streams + static_cast<size_t>(r) * 3u * hidden;
    const float* s1 = s0 + hidden;
    const float* s2 = s1 + hidden;
    float* dst = out + static_cast<size_t>(r) * hidden;
    st_pdl_wait();

    bool aligned4 = ((hidden & 3u) == 0u)
        && ((reinterpret_cast<uintptr_t>(streams) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u)
        && (norm_w == nullptr || (reinterpret_cast<uintptr_t>(norm_w) & 15u) == 0u);

    if (norm_w == nullptr) {
        if (aligned4) {
            uint32_t h4 = hidden >> 2;
            const float4* p0 = reinterpret_cast<const float4*>(s0);
            const float4* p1 = reinterpret_cast<const float4*>(s1);
            const float4* p2 = reinterpret_cast<const float4*>(s2);
            float4* po = reinterpret_cast<float4*>(dst);
            for (uint32_t i = tid; i < h4; i += blockDim.x) {
                float4 x0 = __ldg(p0 + i);
                float4 x1 = __ldg(p1 + i);
                float4 x2 = __ldg(p2 + i);
                po[i] = make_float4(
                    fmaf(a0, x0.x, fmaf(a1, x1.x, a2 * x2.x)),
                    fmaf(a0, x0.y, fmaf(a1, x1.y, a2 * x2.y)),
                    fmaf(a0, x0.z, fmaf(a1, x1.z, a2 * x2.z)),
                    fmaf(a0, x0.w, fmaf(a1, x1.w, a2 * x2.w))
                );
            }
        } else {
            for (uint32_t d = tid; d < hidden; d += blockDim.x) {
                dst[d] = fmaf(a0, s0[d], fmaf(a1, s1[d], a2 * s2[d]));
            }
        }
        return;
    }

    __shared__ float s_w[8];
    if (aligned4 && hidden <= 3072u) {
        uint32_t h4 = hidden >> 2;
        const float4* p0 = reinterpret_cast<const float4*>(s0);
        const float4* p1 = reinterpret_cast<const float4*>(s1);
        const float4* p2 = reinterpret_cast<const float4*>(s2);
        const float4* pw = reinterpret_cast<const float4*>(norm_w);
        float4* po = reinterpret_cast<float4*>(dst);

        float4 vreg[3];
        float sq = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 3u; ++k) {
            uint32_t i = tid + k * 256u;
            if (i < h4) {
                float4 x0 = __ldg(p0 + i);
                float4 x1 = __ldg(p1 + i);
                float4 x2 = __ldg(p2 + i);
                float4 v = make_float4(
                    fmaf(a0, x0.x, fmaf(a1, x1.x, a2 * x2.x)),
                    fmaf(a0, x0.y, fmaf(a1, x1.y, a2 * x2.y)),
                    fmaf(a0, x0.z, fmaf(a1, x1.z, a2 * x2.z)),
                    fmaf(a0, x0.w, fmaf(a1, x1.w, a2 * x2.w))
                );
                vreg[k] = v;
                sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
            }
        }
        float tot = nc_block256_sum(sq, s_w);
        float inv = rsqrtf(tot / static_cast<float>(hidden) + eps);
        #pragma unroll
        for (uint32_t k = 0u; k < 3u; ++k) {
            uint32_t i = tid + k * 256u;
            if (i < h4) {
                float4 w4 = __ldg(pw + i);
                float4 v = vreg[k];
                po[i] = make_float4(
                    v.x * inv * w4.x,
                    v.y * inv * w4.y,
                    v.z * inv * w4.z,
                    v.w * inv * w4.w
                );
            }
        }
        return;
    }

    float sq = 0.0f;
    for (uint32_t d = tid; d < hidden; d += blockDim.x) {
        float v = fmaf(a0, s0[d], fmaf(a1, s1[d], a2 * s2[d]));
        sq = fmaf(v, v, sq);
    }
    float tot = nc_block256_sum(sq, s_w);
    float inv = rsqrtf(tot / static_cast<float>(hidden) + eps);
    for (uint32_t d = tid; d < hidden; d += blockDim.x) {
        float v = fmaf(a0, s0[d], fmaf(a1, s1[d], a2 * s2[d]));
        dst[d] = v * inv * norm_w[d];
    }
}

// Grid: (rows, 1, 1), Block: 256.
// Reads `streams [rows, 3, hidden]` ONCE and produces BOTH `out_a` and `out_b`.
extern "C" __global__ void smalltide_nemochonk_wide_read_dual_rmsnorm_f32(
    float* __restrict__ out_a,
    float* __restrict__ out_b,
    const float* __restrict__ streams,
    float aa0,
    float aa1,
    float aa2,
    const float* __restrict__ norm_w_a,
    float ab0,
    float ab1,
    float ab2,
    const float* __restrict__ norm_w_b,
    uint32_t rows,
    uint32_t hidden,
    float eps
) {
    uint32_t r = blockIdx.x;
    if (r >= rows) return;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;

    const float* s0 = streams + static_cast<size_t>(r) * 3u * hidden;
    const float* s1 = s0 + hidden;
    const float* s2 = s1 + hidden;
    float* dst_a = out_a + static_cast<size_t>(r) * hidden;
    float* dst_b = out_b + static_cast<size_t>(r) * hidden;

    __shared__ float s_red[2][8];
    __shared__ float s_inv[2];

    bool aligned4 = ((hidden & 3u) == 0u)
        && ((reinterpret_cast<uintptr_t>(streams) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(out_a) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(out_b) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(norm_w_a) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(norm_w_b) & 15u) == 0u);

    if (aligned4 && hidden <= 3072u) {
        uint32_t h4 = hidden >> 2;
        const float4* p0 = reinterpret_cast<const float4*>(s0);
        const float4* p1 = reinterpret_cast<const float4*>(s1);
        const float4* p2 = reinterpret_cast<const float4*>(s2);
        const float4* pwa = reinterpret_cast<const float4*>(norm_w_a);
        const float4* pwb = reinterpret_cast<const float4*>(norm_w_b);
        float4* poa = reinterpret_cast<float4*>(dst_a);
        float4* pob = reinterpret_cast<float4*>(dst_b);

        float4 va[3], vb[3];
        float sq_a = 0.0f, sq_b = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 3u; ++k) {
            uint32_t i = tid + k * 256u;
            if (i < h4) {
                float4 x0 = __ldg(p0 + i);
                float4 x1 = __ldg(p1 + i);
                float4 x2 = __ldg(p2 + i);
                float4 a = make_float4(
                    fmaf(aa0, x0.x, fmaf(aa1, x1.x, aa2 * x2.x)),
                    fmaf(aa0, x0.y, fmaf(aa1, x1.y, aa2 * x2.y)),
                    fmaf(aa0, x0.z, fmaf(aa1, x1.z, aa2 * x2.z)),
                    fmaf(aa0, x0.w, fmaf(aa1, x1.w, aa2 * x2.w))
                );
                float4 b = make_float4(
                    fmaf(ab0, x0.x, fmaf(ab1, x1.x, ab2 * x2.x)),
                    fmaf(ab0, x0.y, fmaf(ab1, x1.y, ab2 * x2.y)),
                    fmaf(ab0, x0.z, fmaf(ab1, x1.z, ab2 * x2.z)),
                    fmaf(ab0, x0.w, fmaf(ab1, x1.w, ab2 * x2.w))
                );
                va[k] = a;
                vb[k] = b;
                sq_a = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, sq_a))));
                sq_b = fmaf(b.x, b.x, fmaf(b.y, b.y, fmaf(b.z, b.z, fmaf(b.w, b.w, sq_b))));
            }
        }
        float wa = wave32_sum(sq_a);
        float wb = wave32_sum(sq_b);
        if (lane == 0u) {
            s_red[0][wid] = wa;
            s_red[1][wid] = wb;
        }
        __syncthreads();
        float tot_a = wave32_sum((lane < 8u) ? s_red[0][lane] : 0.0f);
        float tot_b = wave32_sum((lane < 8u) ? s_red[1][lane] : 0.0f);
        float ia = rsqrtf(tot_a / static_cast<float>(hidden) + eps);
        float ib = rsqrtf(tot_b / static_cast<float>(hidden) + eps);
        #pragma unroll
        for (uint32_t k = 0u; k < 3u; ++k) {
            uint32_t i = tid + k * 256u;
            if (i < h4) {
                float4 w4a = __ldg(pwa + i);
                float4 w4b = __ldg(pwb + i);
                float4 a = va[k];
                float4 b = vb[k];
                poa[i] = make_float4(a.x * ia * w4a.x, a.y * ia * w4a.y, a.z * ia * w4a.z, a.w * ia * w4a.w);
                pob[i] = make_float4(b.x * ib * w4b.x, b.y * ib * w4b.y, b.z * ib * w4b.z, b.w * ib * w4b.w);
            }
        }
        return;
    }

    float sq_a = 0.0f, sq_b = 0.0f;
    for (uint32_t d = tid; d < hidden; d += blockDim.x) {
        float x0 = s0[d], x1 = s1[d], x2 = s2[d];
        float a = fmaf(aa0, x0, fmaf(aa1, x1, aa2 * x2));
        float b = fmaf(ab0, x0, fmaf(ab1, x1, ab2 * x2));
        sq_a = fmaf(a, a, sq_a);
        sq_b = fmaf(b, b, sq_b);
    }
    float wa = wave32_sum(sq_a);
    float wb = wave32_sum(sq_b);
    if (lane == 0u) {
        s_red[0][wid] = wa;
        s_red[1][wid] = wb;
    }
    __syncthreads();
    if (wid < 2u) {
        float v = (lane < 8u) ? s_red[wid][lane] : 0.0f;
        float tot = wave32_sum(v);
        if (lane == 0u) s_inv[wid] = rsqrtf(tot / static_cast<float>(hidden) + eps);
    }
    __syncthreads();
    float ia = s_inv[0], ib = s_inv[1];
    for (uint32_t d = tid; d < hidden; d += blockDim.x) {
        float x0 = s0[d], x1 = s1[d], x2 = s2[d];
        float a = fmaf(aa0, x0, fmaf(aa1, x1, aa2 * x2));
        float b = fmaf(ab0, x0, fmaf(ab1, x1, ab2 * x2));
        dst_a[d] = a * ia * norm_w_a[d];
        dst_b[d] = b * ib * norm_w_b[d];
    }
}

// Grid: (ceil(units / 256), rows, 1), Block: 256.
// In-place update: `streams[r, s, d] = gamma[s] * streams[r, s, d] + w[s] * u`.
extern "C" __global__ void smalltide_nemochonk_wide_write_f32(
    float* __restrict__ streams,
    const float* __restrict__ update,
    const float* __restrict__ add_update2,
    float g0,
    float g1,
    float g2,
    float w0,
    float w1,
    float w2,
    uint32_t rows,
    uint32_t hidden
) {
    uint32_t r = blockIdx.y;
    if (r >= rows) return;
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;

    bool aligned4 = ((hidden & 3u) == 0u)
        && ((reinterpret_cast<uintptr_t>(streams) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(update) & 15u) == 0u)
        && (add_update2 == nullptr || (reinterpret_cast<uintptr_t>(add_update2) & 15u) == 0u);

    float* s0 = streams + static_cast<size_t>(r) * 3u * hidden;
    float* s1 = s0 + hidden;
    float* s2 = s1 + hidden;
    const float* u1 = update + static_cast<size_t>(r) * hidden;
    const float* u2 = (add_update2 != nullptr) ? (add_update2 + static_cast<size_t>(r) * hidden) : nullptr;

    if (aligned4) {
        uint32_t h4 = hidden >> 2;
        if (tid >= h4) return;
        float4* p0 = reinterpret_cast<float4*>(s0);
        float4* p1 = reinterpret_cast<float4*>(s1);
        float4* p2 = reinterpret_cast<float4*>(s2);
        float4 uv = __ldg(reinterpret_cast<const float4*>(u1) + tid);
        if (u2 != nullptr) {
            float4 uv2 = __ldg(reinterpret_cast<const float4*>(u2) + tid);
            uv.x += uv2.x; uv.y += uv2.y; uv.z += uv2.z; uv.w += uv2.w;
        }
        float4 x0 = p0[tid];
        float4 x1 = p1[tid];
        float4 x2 = p2[tid];
        p0[tid] = make_float4(fmaf(g0, x0.x, w0 * uv.x), fmaf(g0, x0.y, w0 * uv.y), fmaf(g0, x0.z, w0 * uv.z), fmaf(g0, x0.w, w0 * uv.w));
        p1[tid] = make_float4(fmaf(g1, x1.x, w1 * uv.x), fmaf(g1, x1.y, w1 * uv.y), fmaf(g1, x1.z, w1 * uv.z), fmaf(g1, x1.w, w1 * uv.w));
        p2[tid] = make_float4(fmaf(g2, x2.x, w2 * uv.x), fmaf(g2, x2.y, w2 * uv.y), fmaf(g2, x2.z, w2 * uv.z), fmaf(g2, x2.w, w2 * uv.w));
    } else {
        for (uint32_t d = tid; d < hidden; d += gridDim.x * blockDim.x) {
            float u = u1[d] + ((u2 != nullptr) ? u2[d] : 0.0f);
            s0[d] = fmaf(g0, s0[d], w0 * u);
            s1[d] = fmaf(g1, s1[d], w1 * u);
            s2[d] = fmaf(g2, s2[d], w2 * u);
        }
    }
}

// Fused `wide_write` + immediately following `wide_read_rmsnorm` (eliminates 1 launch & global round-trip).
// Grid: (rows, 1, 1), Block: 256.
extern "C" __global__ void smalltide_nemochonk_wide_write_read_rmsnorm_f32(
    float* __restrict__ out,
    float* __restrict__ streams,
    const float* __restrict__ update,
    const float* __restrict__ add_update2,
    float g0,
    float g1,
    float g2,
    float w0,
    float w1,
    float w2,
    float a0,
    float a1,
    float a2,
    const float* __restrict__ norm_w,
    uint32_t rows,
    uint32_t hidden,
    float eps
) {
    uint32_t r = blockIdx.x;
    if (r >= rows) return;
    uint32_t tid = threadIdx.x;

    float* s0 = streams + static_cast<size_t>(r) * 3u * hidden;
    float* s1 = s0 + hidden;
    float* s2 = s1 + hidden;
    const float* u1 = update + static_cast<size_t>(r) * hidden;
    const float* u2 = (add_update2 != nullptr) ? (add_update2 + static_cast<size_t>(r) * hidden) : nullptr;
    float* dst = out + static_cast<size_t>(r) * hidden;
    __shared__ float s_warp[8];

    bool aligned4 = ((hidden & 3u) == 0u)
        && ((reinterpret_cast<uintptr_t>(streams) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(update) & 15u) == 0u)
        && (add_update2 == nullptr || (reinterpret_cast<uintptr_t>(add_update2) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u)
        && (norm_w == nullptr || (reinterpret_cast<uintptr_t>(norm_w) & 15u) == 0u);

    if (aligned4 && hidden <= 3072u) {
        uint32_t h4 = hidden >> 2;
        float4* p0 = reinterpret_cast<float4*>(s0);
        float4* p1 = reinterpret_cast<float4*>(s1);
        float4* p2 = reinterpret_cast<float4*>(s2);
        const float4* pu1 = reinterpret_cast<const float4*>(u1);
        const float4* pu2 = reinterpret_cast<const float4*>(u2);
        float4* po = reinterpret_cast<float4*>(dst);
        st_pdl_wait();

        float4 vreg[3];
        float sq = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 3u; ++k) {
            uint32_t i = tid + k * 256u;
            if (i < h4) {
                float4 uv = __ldg(pu1 + i);
                if (pu2 != nullptr) {
                    float4 uv2 = __ldg(pu2 + i);
                    uv.x += uv2.x; uv.y += uv2.y; uv.z += uv2.z; uv.w += uv2.w;
                }
                float4 x0 = p0[i];
                float4 x1 = p1[i];
                float4 x2 = p2[i];
                float4 nx0 = make_float4(fmaf(g0, x0.x, w0 * uv.x), fmaf(g0, x0.y, w0 * uv.y), fmaf(g0, x0.z, w0 * uv.z), fmaf(g0, x0.w, w0 * uv.w));
                float4 nx1 = make_float4(fmaf(g1, x1.x, w1 * uv.x), fmaf(g1, x1.y, w1 * uv.y), fmaf(g1, x1.z, w1 * uv.z), fmaf(g1, x1.w, w1 * uv.w));
                float4 nx2 = make_float4(fmaf(g2, x2.x, w2 * uv.x), fmaf(g2, x2.y, w2 * uv.y), fmaf(g2, x2.z, w2 * uv.z), fmaf(g2, x2.w, w2 * uv.w));
                p0[i] = nx0;
                p1[i] = nx1;
                p2[i] = nx2;
                float4 m = make_float4(
                    fmaf(a0, nx0.x, fmaf(a1, nx1.x, a2 * nx2.x)),
                    fmaf(a0, nx0.y, fmaf(a1, nx1.y, a2 * nx2.y)),
                    fmaf(a0, nx0.z, fmaf(a1, nx1.z, a2 * nx2.z)),
                    fmaf(a0, nx0.w, fmaf(a1, nx1.w, a2 * nx2.w))
                );
                vreg[k] = m;
                if (norm_w != nullptr) {
                    sq = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, fmaf(m.w, m.w, sq))));
                } else {
                    po[i] = m;
                }
            }
        }
        if (norm_w == nullptr) return;

        float tot = nc_block256_sum(sq, s_warp);
        float inv = rsqrtf(tot / static_cast<float>(hidden) + eps);
        const float4* pw = reinterpret_cast<const float4*>(norm_w);
        #pragma unroll
        for (uint32_t k = 0u; k < 3u; ++k) {
            uint32_t i = tid + k * 256u;
            if (i < h4) {
                float4 w4 = __ldg(pw + i);
                float4 m = vreg[k];
                po[i] = make_float4(m.x * inv * w4.x, m.y * inv * w4.y, m.z * inv * w4.z, m.w * inv * w4.w);
            }
        }
        return;
    }

    st_pdl_wait();
    float sq = 0.0f;
    for (uint32_t d = tid; d < hidden; d += blockDim.x) {
        float u = u1[d] + ((u2 != nullptr) ? u2[d] : 0.0f);
        float nx0 = fmaf(g0, s0[d], w0 * u);
        float nx1 = fmaf(g1, s1[d], w1 * u);
        float nx2 = fmaf(g2, s2[d], w2 * u);
        s0[d] = nx0; s1[d] = nx1; s2[d] = nx2;
        float m = fmaf(a0, nx0, fmaf(a1, nx1, a2 * nx2));
        if (norm_w != nullptr) {
            sq = fmaf(m, m, sq);
        } else {
            dst[d] = m;
        }
    }
    if (norm_w == nullptr) return;
    float tot = nc_block256_sum(sq, s_warp);
    float inv = rsqrtf(tot / static_cast<float>(hidden) + eps);
    for (uint32_t d = tid; d < hidden; d += blockDim.x) {
        float m = fmaf(a0, s0[d], fmaf(a1, s1[d], a2 * s2[d]));
        dst[d] = m * inv * norm_w[d];
    }
}

// Fused `wide_write` + immediately following `wide_read_dual_rmsnorm`.
// Grid: (rows, 1, 1), Block: 256.
extern "C" __global__ void smalltide_nemochonk_wide_write_read_dual_rmsnorm_f32(
    float* __restrict__ out_a,
    float* __restrict__ out_b,
    float* __restrict__ streams,
    const float* __restrict__ update,
    const float* __restrict__ add_update2,
    float g0,
    float g1,
    float g2,
    float w0,
    float w1,
    float w2,
    float aa0,
    float aa1,
    float aa2,
    const float* __restrict__ norm_w_a,
    float ab0,
    float ab1,
    float ab2,
    const float* __restrict__ norm_w_b,
    uint32_t rows,
    uint32_t hidden,
    float eps
) {
    uint32_t r = blockIdx.x;
    if (r >= rows) return;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;

    float* s0 = streams + static_cast<size_t>(r) * 3u * hidden;
    float* s1 = s0 + hidden;
    float* s2 = s1 + hidden;
    const float* u1 = update + static_cast<size_t>(r) * hidden;
    const float* u2 = (add_update2 != nullptr) ? (add_update2 + static_cast<size_t>(r) * hidden) : nullptr;
    float* dst_a = out_a + static_cast<size_t>(r) * hidden;
    float* dst_b = out_b + static_cast<size_t>(r) * hidden;

    __shared__ float s_red[2][8];
    __shared__ float s_inv[2];

    bool aligned4 = ((hidden & 3u) == 0u)
        && ((reinterpret_cast<uintptr_t>(streams) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(update) & 15u) == 0u)
        && (add_update2 == nullptr || (reinterpret_cast<uintptr_t>(add_update2) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(out_a) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(out_b) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(norm_w_a) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(norm_w_b) & 15u) == 0u);
    st_pdl_wait();

    if (aligned4 && hidden <= 3072u) {
        uint32_t h4 = hidden >> 2;
        float4* p0 = reinterpret_cast<float4*>(s0);
        float4* p1 = reinterpret_cast<float4*>(s1);
        float4* p2 = reinterpret_cast<float4*>(s2);
        const float4* pu1 = reinterpret_cast<const float4*>(u1);
        const float4* pu2 = reinterpret_cast<const float4*>(u2);
        const float4* pwa = reinterpret_cast<const float4*>(norm_w_a);
        const float4* pwb = reinterpret_cast<const float4*>(norm_w_b);
        float4* poa = reinterpret_cast<float4*>(dst_a);
        float4* pob = reinterpret_cast<float4*>(dst_b);

        float4 va[3], vb[3];
        float sq_a = 0.0f, sq_b = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 3u; ++k) {
            uint32_t i = tid + k * 256u;
            if (i < h4) {
                float4 uv = __ldg(pu1 + i);
                if (pu2 != nullptr) {
                    float4 uv2 = __ldg(pu2 + i);
                    uv.x += uv2.x; uv.y += uv2.y; uv.z += uv2.z; uv.w += uv2.w;
                }
                float4 x0 = p0[i];
                float4 x1 = p1[i];
                float4 x2 = p2[i];
                float4 nx0 = make_float4(fmaf(g0, x0.x, w0 * uv.x), fmaf(g0, x0.y, w0 * uv.y), fmaf(g0, x0.z, w0 * uv.z), fmaf(g0, x0.w, w0 * uv.w));
                float4 nx1 = make_float4(fmaf(g1, x1.x, w1 * uv.x), fmaf(g1, x1.y, w1 * uv.y), fmaf(g1, x1.z, w1 * uv.z), fmaf(g1, x1.w, w1 * uv.w));
                float4 nx2 = make_float4(fmaf(g2, x2.x, w2 * uv.x), fmaf(g2, x2.y, w2 * uv.y), fmaf(g2, x2.z, w2 * uv.z), fmaf(g2, x2.w, w2 * uv.w));
                p0[i] = nx0;
                p1[i] = nx1;
                p2[i] = nx2;
                float4 a = make_float4(
                    fmaf(aa0, nx0.x, fmaf(aa1, nx1.x, aa2 * nx2.x)),
                    fmaf(aa0, nx0.y, fmaf(aa1, nx1.y, aa2 * nx2.y)),
                    fmaf(aa0, nx0.z, fmaf(aa1, nx1.z, aa2 * nx2.z)),
                    fmaf(aa0, nx0.w, fmaf(aa1, nx1.w, aa2 * nx2.w))
                );
                float4 b = make_float4(
                    fmaf(ab0, nx0.x, fmaf(ab1, nx1.x, ab2 * nx2.x)),
                    fmaf(ab0, nx0.y, fmaf(ab1, nx1.y, ab2 * nx2.y)),
                    fmaf(ab0, nx0.z, fmaf(ab1, nx1.z, ab2 * nx2.z)),
                    fmaf(ab0, nx0.w, fmaf(ab1, nx1.w, ab2 * nx2.w))
                );
                va[k] = a;
                vb[k] = b;
                sq_a = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, sq_a))));
                sq_b = fmaf(b.x, b.x, fmaf(b.y, b.y, fmaf(b.z, b.z, fmaf(b.w, b.w, sq_b))));
            }
        }
        float wa = wave32_sum(sq_a);
        float wb = wave32_sum(sq_b);
        if (lane == 0u) {
            s_red[0][wid] = wa;
            s_red[1][wid] = wb;
        }
        __syncthreads();
        float tot_a = wave32_sum((lane < 8u) ? s_red[0][lane] : 0.0f);
        float tot_b = wave32_sum((lane < 8u) ? s_red[1][lane] : 0.0f);
        float ia = rsqrtf(tot_a / static_cast<float>(hidden) + eps);
        float ib = rsqrtf(tot_b / static_cast<float>(hidden) + eps);
        #pragma unroll
        for (uint32_t k = 0u; k < 3u; ++k) {
            uint32_t i = tid + k * 256u;
            if (i < h4) {
                float4 w4a = __ldg(pwa + i);
                float4 w4b = __ldg(pwb + i);
                float4 a = va[k];
                float4 b = vb[k];
                poa[i] = make_float4(a.x * ia * w4a.x, a.y * ia * w4a.y, a.z * ia * w4a.z, a.w * ia * w4a.w);
                pob[i] = make_float4(b.x * ib * w4b.x, b.y * ib * w4b.y, b.z * ib * w4b.z, b.w * ib * w4b.w);
            }
        }
        return;
    }

    float sq_a = 0.0f, sq_b = 0.0f;
    for (uint32_t d = tid; d < hidden; d += blockDim.x) {
        float u = u1[d] + ((u2 != nullptr) ? u2[d] : 0.0f);
        float nx0 = fmaf(g0, s0[d], w0 * u);
        float nx1 = fmaf(g1, s1[d], w1 * u);
        float nx2 = fmaf(g2, s2[d], w2 * u);
        s0[d] = nx0; s1[d] = nx1; s2[d] = nx2;
        float a = fmaf(aa0, nx0, fmaf(aa1, nx1, aa2 * nx2));
        float b = fmaf(ab0, nx0, fmaf(ab1, nx1, ab2 * nx2));
        sq_a = fmaf(a, a, sq_a);
        sq_b = fmaf(b, b, sq_b);
    }
    float wa = wave32_sum(sq_a);
    float wb = wave32_sum(sq_b);
    if (lane == 0u) {
        s_red[0][wid] = wa;
        s_red[1][wid] = wb;
    }
    __syncthreads();
    if (wid < 2u) {
        float v = (lane < 8u) ? s_red[wid][lane] : 0.0f;
        float tot = wave32_sum(v);
        if (lane == 0u) s_inv[wid] = rsqrtf(tot / static_cast<float>(hidden) + eps);
    }
    __syncthreads();
    float ia = s_inv[0], ib = s_inv[1];
    for (uint32_t d = tid; d < hidden; d += blockDim.x) {
        float x0 = s0[d], x1 = s1[d], x2 = s2[d];
        float a = fmaf(aa0, x0, fmaf(aa1, x1, aa2 * x2));
        float b = fmaf(ab0, x0, fmaf(ab1, x1, ab2 * x2));
        dst_a[d] = a * ia * norm_w_a[d];
        dst_b[d] = b * ib * norm_w_b[d];
    }
}

// ---------------------------------------------------------------------------
// 2. Clamped ReLU^2 (`out` may alias `x`)
// ---------------------------------------------------------------------------
// Grid: (ceil(n / (256 * 4)), 1, 1), Block: 256.
extern "C" __global__ void smalltide_nemochonk_clamped_relu2_f32(
    float* __restrict__ out,
    const float* __restrict__ x,
    uint32_t n,
    float clamp_scale
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t idx4 = tid << 2;
    if (idx4 >= n) return;
    st_pdl_wait();

    bool aligned4 = (idx4 + 3u < n)
        && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u);
    if (aligned4) {
        float4 v = reinterpret_cast<const float4*>(x)[tid];
        reinterpret_cast<float4*>(out)[tid] = make_float4(
            nc_clamped_relu2(v.x, clamp_scale),
            nc_clamped_relu2(v.y, clamp_scale),
            nc_clamped_relu2(v.z, clamp_scale),
            nc_clamped_relu2(v.w, clamp_scale)
        );
    } else {
        for (uint32_t i = idx4; i < min(idx4 + 4u, n); ++i) {
            out[i] = nc_clamped_relu2(x[i], clamp_scale);
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Gated DeltaProduct (GDP: H=24, P=3, Dk=128, Dv=64, Head-Outer K/V/beta)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void nc_gdp_step_block(
    float4& s0,
    float4& s1,
    float4& s2,
    float4& s3,
    const float* __restrict__ tok_qkv,
    const float* __restrict__ a_raw_row,
    const float* __restrict__ b_raw_row,
    float a_log_exp,
    float dt_b,
    float decay_lower_bound,
    uint32_t num_heads,
    uint32_t num_householder,
    uint32_t h,
    uint32_t v0,
    uint32_t lane,
    size_t k_off_base,
    size_t v_off_base
) {
    // 1. Decay ONCE per token
    float a = a_raw_row[h] + dt_b;
    float sp = (a > 20.0f) ? a : log1pf(expf(a));
    float g = fmaxf(-a_log_exp * sp, decay_lower_bound);
    float decay = expf(g);

    s0.x *= decay; s0.y *= decay; s0.z *= decay; s0.w *= decay;
    s1.x *= decay; s1.y *= decay; s1.z *= decay; s1.w *= decay;
    s2.x *= decay; s2.y *= decay; s2.z *= decay; s2.w *= decay;
    s3.x *= decay; s3.y *= decay; s3.z *= decay; s3.w *= decay;

    // 2. P Householder delta steps (Head-Outer `[H, P, D]`)
    const float* vp_base = tok_qkv + v_off_base;
    for (uint32_t p = 0u; p < num_householder; ++p) {
        size_t hp = static_cast<size_t>(h) * num_householder + p;
        const float4* kp_ptr = reinterpret_cast<const float4*>(tok_qkv + k_off_base + hp * 128u);
        float4 kv = __ldg(kp_ptr + lane);
        float k2 = wave32_sum(fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w))));
        float kinv = rsqrtf(k2 + 1e-6f);
        kv.x *= kinv; kv.y *= kinv; kv.z *= kinv; kv.w *= kinv;

        float beta = 1.0f / (1.0f + expf(-__ldg(b_raw_row + hp)));

        float p0 = wave32_sum(fmaf(s0.x, kv.x, fmaf(s0.y, kv.y, fmaf(s0.z, kv.z, s0.w * kv.w))));
        float p1 = wave32_sum(fmaf(s1.x, kv.x, fmaf(s1.y, kv.y, fmaf(s1.z, kv.z, s1.w * kv.w))));
        float p2 = wave32_sum(fmaf(s2.x, kv.x, fmaf(s2.y, kv.y, fmaf(s2.z, kv.z, s2.w * kv.w))));
        float p3 = wave32_sum(fmaf(s3.x, kv.x, fmaf(s3.y, kv.y, fmaf(s3.z, kv.z, s3.w * kv.w))));

        const float* vp = vp_base + hp * 64u + v0;
        float d0 = (__ldg(vp + 0u) - p0) * beta;
        float d1 = (__ldg(vp + 1u) - p1) * beta;
        float d2 = (__ldg(vp + 2u) - p2) * beta;
        float d3 = (__ldg(vp + 3u) - p3) * beta;

        s0.x = fmaf(d0, kv.x, s0.x); s0.y = fmaf(d0, kv.y, s0.y); s0.z = fmaf(d0, kv.z, s0.z); s0.w = fmaf(d0, kv.w, s0.w);
        s1.x = fmaf(d1, kv.x, s1.x); s1.y = fmaf(d1, kv.y, s1.y); s1.z = fmaf(d1, kv.z, s1.z); s1.w = fmaf(d1, kv.w, s1.w);
        s2.x = fmaf(d2, kv.x, s2.x); s2.y = fmaf(d2, kv.y, s2.y); s2.z = fmaf(d2, kv.z, s2.z); s2.w = fmaf(d2, kv.w, s2.w);
        s3.x = fmaf(d3, kv.x, s3.x); s3.y = fmaf(d3, kv.y, s3.y); s3.z = fmaf(d3, kv.z, s3.z); s3.w = fmaf(d3, kv.w, s3.w);
    }
}

// Grid: (num_heads, 8, 1), Block: 64 (2 warps/block, 4 v-rows/warp -> 8 v-rows/block = 192 CTAs for H=24).
extern "C" __global__ void smalltide_nemochonk_gdp_recurrent_f32(
    float* __restrict__ out,
    float* __restrict__ state_out,
    const float* __restrict__ state_in,
    const float* __restrict__ qkv_conv,
    const float* __restrict__ a_raw,
    const float* __restrict__ b_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    uint32_t num_heads,
    uint32_t num_householder,
    float decay_lower_bound,
    uint32_t rows
) {
    uint32_t h = blockIdx.x;
    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t v0 = blockIdx.y * 8u + wid * 4u;
    if (h >= num_heads || v0 + 3u >= 64u) return;

    float a_log_exp = expf(a_log[h]);
    float dt_b = dt_bias[h];
    st_pdl_wait();

    const float4* sin4 = reinterpret_cast<const float4*>(state_in);
    size_t head_v0 = static_cast<size_t>(h) * 64u + v0;
    float4 s0 = st_ld_cs_f4(sin4 + (head_v0 + 0u) * 32u + lane);
    float4 s1 = st_ld_cs_f4(sin4 + (head_v0 + 1u) * 32u + lane);
    float4 s2 = st_ld_cs_f4(sin4 + (head_v0 + 2u) * 32u + lane);
    float4 s3 = st_ld_cs_f4(sin4 + (head_v0 + 3u) * 32u + lane);

    const float inv_sqrt_128 = 0.08838834764831845f;
    size_t k_off_base = static_cast<size_t>(num_heads) * 128u;
    size_t v_off_base = k_off_base + static_cast<size_t>(num_heads) * num_householder * 128u;
    size_t qkv_stride = v_off_base + static_cast<size_t>(num_heads) * num_householder * 64u;
    size_t b_stride = static_cast<size_t>(num_heads) * num_householder;

    for (uint32_t t = 0u; t < rows; ++t) {
        const float* tok_qkv = qkv_conv + static_cast<size_t>(t) * qkv_stride;
        nc_gdp_step_block(
            s0, s1, s2, s3,
            tok_qkv,
            a_raw + static_cast<size_t>(t) * num_heads,
            b_raw + static_cast<size_t>(t) * b_stride,
            a_log_exp, dt_b, decay_lower_bound,
            num_heads, num_householder, h, v0, lane,
            k_off_base, v_off_base
        );

        const float4* q_ptr = reinterpret_cast<const float4*>(tok_qkv + static_cast<size_t>(h) * 128u);
        float4 qv = __ldg(q_ptr + lane);
        float q2 = wave32_sum(fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w))));
        float qinv = rsqrtf(q2 + 1e-6f) * inv_sqrt_128;
        qv.x *= qinv; qv.y *= qinv; qv.z *= qinv; qv.w *= qinv;

        float o0 = wave32_sum(fmaf(s0.x, qv.x, fmaf(s0.y, qv.y, fmaf(s0.z, qv.z, s0.w * qv.w))));
        float o1 = wave32_sum(fmaf(s1.x, qv.x, fmaf(s1.y, qv.y, fmaf(s1.z, qv.z, s1.w * qv.w))));
        float o2 = wave32_sum(fmaf(s2.x, qv.x, fmaf(s2.y, qv.y, fmaf(s2.z, qv.z, s2.w * qv.w))));
        float o3 = wave32_sum(fmaf(s3.x, qv.x, fmaf(s3.y, qv.y, fmaf(s3.z, qv.z, s3.w * qv.w))));

        if (lane == 0u) {
            float* dst = out + (static_cast<size_t>(t) * num_heads + h) * 64u + v0;
            dst[0] = o0;
            dst[1] = o1;
            dst[2] = o2;
            dst[3] = o3;
        }
    }

    float4* sout4 = reinterpret_cast<float4*>(state_out);
    st_st_cs_f4(sout4 + (head_v0 + 0u) * 32u + lane, s0);
    st_st_cs_f4(sout4 + (head_v0 + 1u) * 32u + lane, s1);
    st_st_cs_f4(sout4 + (head_v0 + 2u) * 32u + lane, s2);
    st_st_cs_f4(sout4 + (head_v0 + 3u) * 32u + lane, s3);
}

// Nano prefill only (24 heads, 3 Householder steps). One warp owns four
// value rows. Stage the next two tokens in registers while consuming the
// current pair. The state updates keep the decode kernel's FP32 order.
struct NcGdpToken {
    float4 key[4]; // Three Householder keys followed by the query.
    float beta[3], value[3][4], decay;

    __device__ __forceinline__ void load(
        const float* qkv, const float* a, const float* b,
        uint32_t t, uint32_t h, uint32_t v0, uint32_t lane
    ) {
        constexpr uint32_t heads = 24, q_dim = heads * 128;
        constexpr uint32_t v_offset = q_dim * 4, stride = v_offset + heads * 3 * 64;
        const float* x = qkv + static_cast<size_t>(t) * stride;
        decay = a[t * heads + h];
        key[3] = reinterpret_cast<const float4*>(x)[h * 32 + lane];
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            uint32_t hp = h * 3 + j;
            key[j] = reinterpret_cast<const float4*>(x + q_dim)[hp * 32 + lane];
            beta[j] = b[t * heads * 3 + hp];
            #pragma unroll
            for (int i = 0; i < 4; ++i) value[j][i] = x[v_offset + hp * 64 + v0 + i];
        }
    }
};

__device__ __forceinline__ float nc_gdp_dot(float4 a, float4 b) {
    return wave32_sum(fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w))));
}

extern "C" __global__ void smalltide_nemochonk_gdp_prefill_f32(
    float* __restrict__ out,
    float* __restrict__ state_out,
    const float* __restrict__ state_in,
    const float* __restrict__ qkv_conv,
    const float* __restrict__ a_raw,
    const float* __restrict__ b_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    uint32_t num_heads,
    uint32_t num_householder,
    float decay_lower_bound,
    uint32_t rows
) {
    const uint32_t h = blockIdx.x, lane = threadIdx.x & 31u;
    const uint32_t v0 = blockIdx.y * 16u + (threadIdx.x >> 5) * 4u;
    const uint32_t base = (h * 64u + v0) * 32u + lane;
    float4 state[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) state[i] = reinterpret_cast<const float4*>(state_in)[base + i * 32];

    const float log_a = expf(a_log[h]), bias = dt_bias[h];
    NcGdpToken staged[2];
    #pragma unroll
    for (int z = 0; z < 2; ++z) staged[z].load(qkv_conv, a_raw, b_raw, z, h, v0, lane);
    for (uint32_t t = 0; t < rows; t += 2) {
        #pragma unroll
        for (uint32_t z = 0; z < 2; ++z) {
            const NcGdpToken cur = staged[z];
            // Clamp speculative reads, but never update state for a padded row.
            staged[z].load(qkv_conv, a_raw, b_raw, min(t + z + 2u, rows - 1u), h, v0, lane);
            if (t + z >= rows) break;
            float a = cur.decay + bias;
            float decay = expf(fmaxf(-log_a * (a > 20.f ? a : log1pf(expf(a))), decay_lower_bound));
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float4& s = state[i];
                s.x *= decay; s.y *= decay; s.z *= decay; s.w *= decay;
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float4 k = cur.key[j];
                float inv = rsqrtf(nc_gdp_dot(k, k) + 1e-6f);
                if (j == 3) inv *= 0.08838834764831845f;
                k.x *= inv; k.y *= inv; k.z *= inv; k.w *= inv;
                float beta = j < 3 ? 1.f / (1.f + expf(-cur.beta[j])) : 0.f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float4& s = state[i];
                    float dot = nc_gdp_dot(s, k);
                    if (j < 3) {
                        float d = (cur.value[j][i] - dot) * beta;
                        s.x = fmaf(d, k.x, s.x); s.y = fmaf(d, k.y, s.y);
                        s.z = fmaf(d, k.z, s.z); s.w = fmaf(d, k.w, s.w);
                    } else if (lane == 0) {
                        out[((t + z) * num_heads + h) * 64 + v0 + i] = dot;
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) reinterpret_cast<float4*>(state_out)[base + i * 32] = state[i];
}

// =================================================================================================
// Chunkwise WY Tensor Core GDP Prefill (`P = 3` Householder, `H = 24`, `Dk = 128`, `Dv = 64`)
// Treats `C = 16` tokens as `M = 48` micro-steps (`g[3t] = log(alpha_t), g[3t+1] = g[3t+2] = 0`).
// Uses zero extra VRAM by reusing `sc.moe_mid` (80 MiB @ 1024 rows vs 60.1 MiB needed).
// =================================================================================================

// Stage 1: Fully parallel across all `(num_heads=24, ceil(rows/16))` chunks!
// Computes exact FP32 WY factors `T = (I + A)^{-1}`, pre-decayed `k16 = K * exp(gc_last - gc_t)`,
// and causal-decayed `qk16 = mask(Q @ K^T * exp(gc_t - gc_u))` ONCE per chunk (instead of 8x in Stage 2!).
// Grid: (24, ceil(rows / 16), 1), Block: 128 (4 warps). Static SMEM = 41.0 KB (< 48 KB).
extern "C" __global__ void smalltide_nemochonk_gdp_chunk_wy_f32(
    uint16_t* __restrict__ w16_out,
    uint16_t* __restrict__ k16_out,
    float* __restrict__ u32_out,
    uint16_t* __restrict__ q16_out,
    uint16_t* __restrict__ qk16_out,
    float* __restrict__ gc_out,
    const float* __restrict__ qkv_conv,
    const float* __restrict__ a_raw,
    const float* __restrict__ b_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float decay_lower_bound,
    uint32_t rows
) {
    constexpr uint32_t H = 24u;
    constexpr uint32_t C = 16u;
    constexpr uint32_t M = 48u;
    constexpr uint32_t Q_DIM = H * 128u;
    constexpr uint32_t V_OFF = Q_DIM * 4u;
    constexpr uint32_t QKV_STRIDE = V_OFF + H * 3u * 64u;

    const uint32_t h = blockIdx.x;
    const uint32_t t0 = blockIdx.y * C;
    if (h >= H || t0 >= rows) return;

    const uint32_t n_tok = min(C, rows - t0);
    const uint32_t n_m = n_tok * 3u;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t_grp = lane & 3u;
    const uint32_t k_lo = t_grp << 1;
    const uint32_t k_hi = k_lo + 8u;

    __shared__ uint16_t s_k16[M][136]; // 13,056 B (reused for beta*V in Step 6)
    __shared__ uint16_t s_q16[C][136]; //  4,352 B (for hoisting Q @ K^T once per chunk)
    __shared__ float s_a[M][49];       //  9,408 B
    __shared__ float s_t[M][49];       //  9,408 B
    __shared__ uint16_t s_t16[M][56];  //  5,376 B
    __shared__ float s_gc_tok[C];      //     64 B
    __shared__ float s_exp_gc[C];      //     64 B
    __shared__ float s_kdec[C];        //     64 B (precomputed exp(gc_last - gc[t]))
    __shared__ float s_beta[M];        //    192 B
    // Total static SMEM = 41.0 KB (< 48 KB).

    // 1. Inclusive cumsum of log-decay `g_tok[0..n_tok]` -> `s_gc_tok`, `s_exp_gc`, `s_kdec` & `gc_out`.
    if (tid == 0u) {
        float log_a = expf(a_log[h]);
        float bias = dt_bias[h];
        float acc = 0.0f;
        for (uint32_t t = 0u; t < C; ++t) {
            if (t < n_tok) {
                float a = a_raw[(t0 + t) * H + h] + bias;
                float sp = (a > 20.0f) ? a : log1pf(expf(a));
                float g_val = fmaxf(-log_a * sp, decay_lower_bound);
                acc += g_val;
                s_gc_tok[t] = acc;
                s_exp_gc[t] = expf(acc);
                gc_out[(t0 + t) * H + h] = acc;
            } else {
                s_gc_tok[t] = acc;
                s_exp_gc[t] = 0.0f;
            }
        }
        float gc_last = s_gc_tok[n_tok - 1u];
        for (uint32_t t = 0u; t < C; ++t) {
            s_kdec[t] = (t < n_tok) ? expf(gc_last - s_gc_tok[t]) : 0.0f;
        }
    }

    // 2. Load & L2-normalize 48 keys (`s_k16`), 48 betas (`s_beta`), and 16 queries (`s_q16` + `q16_out`).
    for (uint32_t m = wid; m < M; m += 4u) {
        if (m < n_m) {
            uint32_t lt = m / 3u;
            uint32_t j = m - lt * 3u;
            uint32_t t = t0 + lt;
            uint32_t hp = h * 3u + j;
            const float* x = qkv_conv + static_cast<size_t>(t) * QKV_STRIDE;
            float4 kv = __ldg(reinterpret_cast<const float4*>(x + Q_DIM) + hp * 32u + lane);
            float inv = rsqrtf(nc_gdp_dot(kv, kv) + 1e-6f);
            kv.x *= inv; kv.y *= inv; kv.z *= inv; kv.w *= inv;
            uint2 h2 = make_uint2(pack_f16x2_rn(kv.x, kv.y), pack_f16x2_rn(kv.z, kv.w));
            reinterpret_cast<uint2*>(s_k16[m])[lane] = h2;
            if (lane == 0u) {
                float bv = b_raw[static_cast<size_t>(t) * (H * 3u) + hp];
                s_beta[m] = 1.0f / (1.0f + expf(-bv));
            }
        } else {
            reinterpret_cast<uint2*>(s_k16[m])[lane] = make_uint2(0u, 0u);
            if (lane == 0u) s_beta[m] = 0.0f;
        }
    }
    for (uint32_t lt = wid; lt < C; lt += 4u) {
        if (lt < n_tok) {
            uint32_t t = t0 + lt;
            const float* x = qkv_conv + static_cast<size_t>(t) * QKV_STRIDE;
            float4 qv = __ldg(reinterpret_cast<const float4*>(x) + h * 32u + lane);
            float inv = rsqrtf(nc_gdp_dot(qv, qv) + 1e-6f) * 0.08838834764831845f;
            qv.x *= inv; qv.y *= inv; qv.z *= inv; qv.w *= inv;
            uint2 h2 = make_uint2(pack_f16x2_rn(qv.x, qv.y), pack_f16x2_rn(qv.z, qv.w));
            reinterpret_cast<uint2*>(s_q16[lt])[lane] = h2;
            reinterpret_cast<uint2*>(q16_out + (static_cast<size_t>(t) * H + h) * 128u)[lane] = h2;
        } else {
            reinterpret_cast<uint2*>(s_q16[lt])[lane] = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    // 3a. Tensor Core `A[48, 48] = tril(beta * exp(gc_m - gc_u) * (K @ K^T))` (18 tiles across 4 warps!).
    for (uint32_t tile = wid; tile < 18u; tile += 4u) {
        uint32_t mt = tile / 6u;       // 0..2 -> rows [mt*16 .. mt*16+15]
        uint32_t nt = tile - mt * 6u;  // 0..5 -> cols [nt*8  .. nt*8+7]
        uint32_t m_lo = mt * 16u + g;
        uint32_t m_hi = m_lo + 8u;
        uint32_t u0 = nt * 8u;
        if (mt * 16u + 15u <= u0) {
            uint32_t u_c0 = u0 + t_grp * 2u;
            s_a[m_lo][u_c0] = 0.0f; s_a[m_lo][u_c0 + 1u] = 0.0f;
            s_a[m_hi][u_c0] = 0.0f; s_a[m_hi][u_c0 + 1u] = 0.0f;
            continue;
        }
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (uint32_t dk = 0u; dk < 128u; dk += 16u) {
            uint32_t kl = dk + k_lo;
            uint32_t kh = dk + k_hi;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_k16[m_lo][kl]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_k16[m_hi][kl]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_k16[m_lo][kh]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_k16[m_hi][kh]);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_k16[u0 + g][kl]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_k16[u0 + g][kh]);
            st_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
        }
        uint32_t u_c0 = u0 + t_grp * 2u;
        uint32_t u_c1 = u_c0 + 1u;
        float gm_lo = s_gc_tok[m_lo / 3u], bm_lo = s_beta[m_lo];
        float gm_hi = s_gc_tok[m_hi / 3u], bm_hi = s_beta[m_hi];
        s_a[m_lo][u_c0] = (m_lo < n_m && u_c0 < m_lo) ? (bm_lo * expf(gm_lo - s_gc_tok[u_c0 / 3u]) * d0) : 0.0f;
        s_a[m_lo][u_c1] = (m_lo < n_m && u_c1 < m_lo) ? (bm_lo * expf(gm_lo - s_gc_tok[u_c1 / 3u]) * d1) : 0.0f;
        s_a[m_hi][u_c0] = (m_hi < n_m && u_c0 < m_hi) ? (bm_hi * expf(gm_hi - s_gc_tok[u_c0 / 3u]) * d2) : 0.0f;
        s_a[m_hi][u_c1] = (m_hi < n_m && u_c1 < m_hi) ? (bm_hi * expf(gm_hi - s_gc_tok[u_c1 / 3u]) * d3) : 0.0f;
    }

    // 3b. Tensor Core `QK[16, 48] = mask(Q[16, 128] @ K^T[128, 48] * exp(gc_t - gc_u))` ONCE per chunk!
    for (uint32_t nt = wid; nt < 6u; nt += 4u) {
        uint32_t u0 = nt * 8u;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (uint32_t dk = 0u; dk < 128u; dk += 16u) {
            uint32_t kl = dk + k_lo;
            uint32_t kh = dk + k_hi;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q16[g][kl]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q16[g + 8u][kl]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q16[g][kh]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q16[g + 8u][kh]);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_k16[u0 + g][kl]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_k16[u0 + g][kh]);
            st_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
        }
        uint32_t u_c0 = u0 + t_grp * 2u;
        uint32_t u_c1 = u_c0 + 1u;
        uint32_t ut0 = u_c0 / 3u;
        uint32_t ut1 = u_c1 / 3u;
        if (g < n_tok) {
            float v00 = (u_c0 <= g * 3u + 2u && u_c0 < n_m) ? (d0 * expf(s_gc_tok[g] - s_gc_tok[ut0])) : 0.0f;
            float v01 = (u_c1 <= g * 3u + 2u && u_c1 < n_m) ? (d1 * expf(s_gc_tok[g] - s_gc_tok[ut1])) : 0.0f;
            uint32_t pk = pack_f16x2_rn(fminf(fmaxf(v00, -65504.0f), 65504.0f), fminf(fmaxf(v01, -65504.0f), 65504.0f));
            *reinterpret_cast<uint32_t*>(qk16_out + (static_cast<size_t>(t0 + g) * H + h) * 48u + u_c0) = pk;
        }
        if (g + 8u < n_tok) {
            float v10 = (u_c0 <= (g + 8u) * 3u + 2u && u_c0 < n_m) ? (d2 * expf(s_gc_tok[g + 8u] - s_gc_tok[ut0])) : 0.0f;
            float v11 = (u_c1 <= (g + 8u) * 3u + 2u && u_c1 < n_m) ? (d3 * expf(s_gc_tok[g + 8u] - s_gc_tok[ut1])) : 0.0f;
            uint32_t pk = pack_f16x2_rn(fminf(fmaxf(v10, -65504.0f), 65504.0f), fminf(fmaxf(v11, -65504.0f), 65504.0f));
            *reinterpret_cast<uint32_t*>(qk16_out + (static_cast<size_t>(t0 + g + 8u) * H + h) * 48u + u_c0) = pk;
        }
    }
    __syncthreads();

    // 4. Exact FP32 forward substitution `T = (I + A)^{-1}` (`tid < 48`) CONCURRENTLY with:
    //    - writing pre-decayed `k16_out = K * exp(gc_last - gc_t)` (`s_kdec[u/3]`) for Stage 2, AND
    //    - scaling `s_k16[u][0..127]` in-place by `beta[u] * exp(gc[u])` for Step 5 (`tid >= 48`, 0 extra expf!).
    if (tid < M) {
        uint32_t u = tid;
        for (uint32_t m = 0u; m < M; ++m) {
            float val = 0.0f;
            if (m == u && m < n_m) {
                val = 1.0f;
            } else if (m > u && m < n_m) {
                float sum = 0.0f;
                for (uint32_t k = u; k < m; ++k) {
                    sum = fmaf(s_a[m][k], s_t[k][u], sum);
                }
                val = -sum;
            }
            s_t[m][u] = val;
            s_t16[m][u] = __half_as_ushort(__float2half_rn(fminf(fmaxf(val, -65504.0f), 65504.0f)));
        }
    } else {
        uint32_t sid = tid - M;
        for (uint32_t idx = sid; idx < M * 64u; idx += (128u - M)) {
            uint32_t u = idx >> 6;
            uint32_t d2 = idx & 63u;
            if (u < n_m) {
                uint32_t lt = u / 3u;
                __half2 kv = *reinterpret_cast<const __half2*>(&s_k16[u][d2 * 2u]);
                __half2 hdec = __float2half2_rn(s_kdec[lt]);
                __half2 kdec_v = __hmul2(kv, hdec);
                *reinterpret_cast<__half2*>(k16_out + (static_cast<size_t>(t0 * 3u + u) * H + h) * 128u + d2 * 2u) = kdec_v;
                __half2 hs = __float2half2_rn(s_beta[u] * s_exp_gc[lt]);
                *reinterpret_cast<__half2*>(&s_k16[u][d2 * 2u]) = __hmul2(kv, hs);
            }
        }
    }
    __syncthreads();

    // 5. Tensor Core `W[48, 128] = T[48, 48] @ (beta*exp(gc)*K)[48, 128]` -> FP16 `w16_out`.
    // 3 M-tiles x 16 N-tiles = 48 tiles (12 tiles/warp, 3 K-steps of 16 using `nc_ldmatrix_x2_trans`).
    {
        uint32_t ld_mat = (lane >> 3) & 1u;
        uint32_t ld_row = lane & 7u;
        for (uint32_t tile = wid; tile < 48u; tile += 4u) {
            uint32_t mt = tile >> 4;
            uint32_t nt = tile & 15u;
            uint32_t m_lo = mt * 16u + g;
            uint32_t m_hi = m_lo + 8u;
            uint32_t d0_col = nt * 8u;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            uint32_t k_lim = min(48u, (mt + 1u) * 16u); // T is lower-triangular!
            for (uint32_t du = 0u; du < k_lim; du += 16u) {
                uint32_t ul = du + k_lo;
                uint32_t uh = du + k_hi;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_t16[m_lo][ul]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_t16[m_hi][ul]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_t16[m_lo][uh]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_t16[m_hi][uh]);
                uint32_t b0, b1;
                nc_ldmatrix_x2_trans(b0, b1, &s_k16[du + ld_mat * 8u + ld_row][d0_col]);
                st_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
            }
            uint32_t dc0 = d0_col + t_grp * 2u;
            if (m_lo < n_m) {
                uint32_t h2 = pack_f16x2_rn(fminf(fmaxf(d0, -65504.0f), 65504.0f), fminf(fmaxf(d1, -65504.0f), 65504.0f));
                *reinterpret_cast<uint32_t*>(w16_out + (static_cast<size_t>(t0 * 3u + m_lo) * H + h) * 128u + dc0) = h2;
            }
            if (m_hi < n_m) {
                uint32_t h2 = pack_f16x2_rn(fminf(fmaxf(d2, -65504.0f), 65504.0f), fminf(fmaxf(d3, -65504.0f), 65504.0f));
                *reinterpret_cast<uint32_t*>(w16_out + (static_cast<size_t>(t0 * 3u + m_hi) * H + h) * 128u + dc0) = h2;
            }
        }
    }
    __syncthreads();

    // 6. Reuse `s_k16[0..47][0..63]` to stage FP16 `beta[u] * V[u, d]`, then Tensor Core `U = T @ (beta * V)` -> FP32 `u32_out`.
    for (uint32_t idx = tid; idx < M * 32u; idx += 128u) {
        uint32_t u = idx >> 5;
        uint32_t d2 = idx & 31u;
        if (u < n_m) {
            uint32_t lt = u / 3u;
            uint32_t j = u - lt * 3u;
            uint32_t t = t0 + lt;
            uint32_t hp = h * 3u + j;
            const float* x = qkv_conv + static_cast<size_t>(t) * QKV_STRIDE + V_OFF + hp * 64u + d2 * 2u;
            float bv = s_beta[u];
            float v0 = fminf(fmaxf(__ldg(x + 0u) * bv, -65504.0f), 65504.0f);
            float v1 = fminf(fmaxf(__ldg(x + 1u) * bv, -65504.0f), 65504.0f);
            *reinterpret_cast<uint32_t*>(&s_k16[u][d2 * 2u]) = pack_f16x2_rn(v0, v1);
        } else {
            *reinterpret_cast<uint32_t*>(&s_k16[u][d2 * 2u]) = 0u;
        }
    }
    __syncthreads();
    {
        uint32_t ld_mat = (lane >> 3) & 1u;
        uint32_t ld_row = lane & 7u;
        // 3 M-tiles x 8 N-tiles = 24 tiles (6 tiles/warp).
        for (uint32_t tile = wid; tile < 24u; tile += 4u) {
            uint32_t mt = tile >> 3;
            uint32_t nt = tile & 7u;
            uint32_t m_lo = mt * 16u + g;
            uint32_t m_hi = m_lo + 8u;
            uint32_t d0_col = nt * 8u;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            uint32_t k_lim = min(48u, (mt + 1u) * 16u);
            for (uint32_t du = 0u; du < k_lim; du += 16u) {
                uint32_t ul = du + k_lo;
                uint32_t uh = du + k_hi;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_t16[m_lo][ul]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_t16[m_hi][ul]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_t16[m_lo][uh]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_t16[m_hi][uh]);
                uint32_t b0, b1;
                nc_ldmatrix_x2_trans(b0, b1, &s_k16[du + ld_mat * 8u + ld_row][d0_col]);
                st_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
            }
            uint32_t dc0 = d0_col + t_grp * 2u;
            if (m_lo < n_m) {
                float* dst = u32_out + (static_cast<size_t>(t0 * 3u + m_lo) * H + h) * 64u + dc0;
                dst[0] = d0; dst[1] = d1;
            }
            if (m_hi < n_m) {
                float* dst = u32_out + (static_cast<size_t>(t0 * 3u + m_hi) * H + h) * 64u + dc0;
                dst[0] = d2; dst[1] = d3;
            }
        }
    }
}

// Stage 2: Inter-chunk Tensor Core recurrence (`C = 16` tokens = `M = 48` micro-steps per chunk).
// Consumes pre-decayed `k16_in` and precomputed `qk16_in` from Stage 1 (0 redundant Q@K^T, 0 K scaling,
// 0 `s_decay` LUT, fused `s_S` + `s_Sf16` update!).
// Grid: (24, 8, 1) = 192 CTAs, Block: 128 (4 warps). Static SMEM = 41.5 KB (< 48 KB).
extern "C" __global__ void smalltide_nemochonk_gdp_chunk_recur_f32(
    float* __restrict__ out,
    float* __restrict__ state_out,
    const float* __restrict__ state_in,
    const uint16_t* __restrict__ w16_in,
    const uint16_t* __restrict__ k16_in,
    const float* __restrict__ u32_in,
    const uint16_t* __restrict__ q16_in,
    const uint16_t* __restrict__ qk16_in,
    const float* __restrict__ gc_in,
    uint32_t rows
) {
    constexpr uint32_t H = 24u;
    constexpr uint32_t C = 16u;
    constexpr uint32_t M = 48u;

    const uint32_t h = blockIdx.x;
    const uint32_t v0 = blockIdx.y * 8u;
    if (h >= H || v0 >= 64u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t_grp = lane & 3u;
    const uint32_t k_lo = t_grp << 1;
    const uint32_t k_hi = k_lo + 8u;

    __shared__ float s_S[8][132];
    __shared__ uint16_t s_Sf16[8][136];
    __shared__ uint16_t s_W[M][136];   // reused for s_Q[16][136]
    __shared__ uint16_t s_K[M][136];   // already pre-decayed by Stage 1!
    __shared__ uint16_t s_Dt[8][56];   // transposed D[48, 8] -> [8, 48] f16
    __shared__ uint16_t s_QK[C][56];   // precomputed causal-decayed Q@K^T [16, 48] f16
    __shared__ float s_red[4][M][8];   // 4-warp split-K partial sums (6,144 B)
    __shared__ float s_gc[C];

    // Load initial state S[h, v0..v0+8, 0..128] into `s_S` AND cast initial `s_Sf16` once!
    for (uint32_t idx = tid; idx < 8u * 32u; idx += 128u) {
        uint32_t v = idx >> 5;
        uint32_t d4 = idx & 31u;
        float4 sv = reinterpret_cast<const float4*>(state_in)[(static_cast<size_t>(h) * 64u + v0 + v) * 32u + d4];
        reinterpret_cast<float4*>(s_S[v])[d4] = sv;
        reinterpret_cast<uint2*>(s_Sf16[v])[d4] = make_uint2(
            pack_f16x2_rn(fminf(fmaxf(sv.x, -65504.0f), 65504.0f), fminf(fmaxf(sv.y, -65504.0f), 65504.0f)),
            pack_f16x2_rn(fminf(fmaxf(sv.z, -65504.0f), 65504.0f), fminf(fmaxf(sv.w, -65504.0f), 65504.0f))
        );
    }
    __syncthreads();

    const uint32_t n_chunks = (rows + C - 1u) / C;
    for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
        const uint32_t t0 = ch * C;
        const uint32_t n_tok = min(C, rows - t0);
        const uint32_t n_m = n_tok * 3u;
        const uint32_t m0 = t0 * 3u;

        // 1. Load `s_gc`, `s_QK` (1 pass!), `W16 -> s_W`, and pre-decayed `K_dec16 -> s_K`.
        if (tid < C) {
            s_gc[tid] = (tid < n_tok) ? __ldg(gc_in + (t0 + tid) * H + h) : 0.0f;
        }
        if (tid < 96u) {
            uint32_t lt = tid / 6u;
            uint32_t c8 = tid - lt * 6u;
            if (lt < n_tok) {
                reinterpret_cast<uint4*>(s_QK[lt])[c8] =
                    __ldg(reinterpret_cast<const uint4*>(qk16_in + (static_cast<size_t>(t0 + lt) * H + h) * 48u) + c8);
            } else {
                reinterpret_cast<uint4*>(s_QK[lt])[c8] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        for (uint32_t idx = tid; idx < M * 16u; idx += 128u) {
            uint32_t m = idx >> 4;
            uint32_t c8 = idx & 15u;
            if (m < n_m) {
                reinterpret_cast<uint4*>(s_W[m])[c8] =
                    __ldg(reinterpret_cast<const uint4*>(w16_in + (static_cast<size_t>(m0 + m) * H + h) * 128u) + c8);
                reinterpret_cast<uint4*>(s_K[m])[c8] =
                    __ldg(reinterpret_cast<const uint4*>(k16_in + (static_cast<size_t>(m0 + m) * H + h) * 128u) + c8);
            } else {
                uint4 z = make_uint4(0u, 0u, 0u, 0u);
                reinterpret_cast<uint4*>(s_W[m])[c8] = z;
                reinterpret_cast<uint4*>(s_K[m])[c8] = z;
            }
        }
        __syncthreads();

        // 2. `D[48, 8] = U[48, 8] - W[48, 128] @ S^T[128, 8]` (4 warps split K=128 into 4x32!).
        {
            uint32_t k_base = wid * 32u;
            #pragma unroll
            for (uint32_t mt = 0u; mt < 3u; ++mt) {
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                uint32_t r0 = mt * 16u + g;
                uint32_t r1 = r0 + 8u;
                #pragma unroll
                for (uint32_t dk = 0u; dk < 32u; dk += 16u) {
                    uint32_t kl = k_base + dk + k_lo;
                    uint32_t kh = k_base + dk + k_hi;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_W[r0][kl]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_W[r1][kl]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_W[r0][kh]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_W[r1][kh]);
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_Sf16[g][kl]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_Sf16[g][kh]);
                    st_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
                }
                s_red[wid][r0][t_grp * 2u + 0u] = d0;
                s_red[wid][r0][t_grp * 2u + 1u] = d1;
                s_red[wid][r1][t_grp * 2u + 0u] = d2;
                s_red[wid][r1][t_grp * 2u + 1u] = d3;
            }
        }
        __syncthreads();

        // Reduce `D = U - sum_w s_red[w]` into `s_Dt[v][m]` AND load `Q16[16, 128]` into `s_W[0..15]`.
        for (uint32_t idx = tid; idx < M * 8u; idx += 128u) {
            uint32_t m = idx >> 3;
            uint32_t v = idx & 7u;
            if (m < n_m) {
                float ws = s_red[0][m][v] + s_red[1][m][v] + s_red[2][m][v] + s_red[3][m][v];
                float uv = __ldg(u32_in + (static_cast<size_t>(m0 + m) * H + h) * 64u + v0 + v);
                float dv = fminf(fmaxf(uv - ws, -65504.0f), 65504.0f);
                s_Dt[v][m] = __half_as_ushort(__float2half_rn(dv));
            } else {
                s_Dt[v][m] = 0u;
            }
        }
        for (uint32_t idx = tid; idx < C * 16u; idx += 128u) {
            uint32_t lt = idx >> 4;
            uint32_t c8 = idx & 15u;
            if (lt < n_tok) {
                reinterpret_cast<uint4*>(s_W[lt])[c8] =
                    __ldg(reinterpret_cast<const uint4*>(q16_in + (static_cast<size_t>(t0 + lt) * H + h) * 128u) + c8);
            } else {
                reinterpret_cast<uint4*>(s_W[lt])[c8] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // 3. `O_inter[16, 8] = Q[16, 128] @ S^T[128, 8]` (reads `s_Sf16` before Step 6b updates it!).
        {
            uint32_t k_base = wid * 32u;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (uint32_t dk = 0u; dk < 32u; dk += 16u) {
                uint32_t kl = k_base + dk + k_lo;
                uint32_t kh = k_base + dk + k_hi;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_W[g][kl]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_W[g + 8u][kl]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_W[g][kh]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_W[g + 8u][kh]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_Sf16[g][kl]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_Sf16[g][kh]);
                st_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
            }
            s_red[wid][g][t_grp * 2u + 0u] = d0;
            s_red[wid][g][t_grp * 2u + 1u] = d1;
            s_red[wid][g + 8u][t_grp * 2u + 0u] = d2;
            s_red[wid][g + 8u][t_grp * 2u + 1u] = d3;
        }

        // 4a. State update matmul `dS[128, 8] = K_dec^T[128, 48] @ D[48, 8]` into registers (uses only `s_K`, `s_Dt`).
        float su[2][4];
        {
            uint32_t k_wbase = wid * 32u;
            uint32_t mat = lane >> 3;
            uint32_t row_in = lane & 7u;
            #pragma unroll
            for (uint32_t kt = 0u; kt < 2u; ++kt) {
                uint32_t k0 = k_wbase + kt * 16u;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                #pragma unroll
                for (uint32_t dm = 0u; dm < 48u; dm += 16u) {
                    uint32_t a0, a1, a2, a3;
                    uint32_t sm_m = dm + ((mat >> 1) * 8u) + row_in;
                    uint32_t sm_k = k0 + ((mat & 1u) * 8u);
                    nc_ldmatrix_x4_trans(a0, a1, a2, a3, &s_K[sm_m][sm_k]);
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_Dt[g][dm + k_lo]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_Dt[g][dm + k_hi]);
                    st_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
                }
                su[kt][0] = d0; su[kt][1] = d1; su[kt][2] = d2; su[kt][3] = d3;
            }
        }
        __syncthreads();

        // 4b. Warp 0 computes `O = exp(gc_t)*O_inter + QK @ D`, while ALL 4 warps update `s_S` AND `s_Sf16` in-place!
        if (wid == 0u) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (uint32_t dm = 0u; dm < 48u; dm += 16u) {
                uint32_t ml = dm + k_lo;
                uint32_t mh = dm + k_hi;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_QK[g][ml]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_QK[g + 8u][ml]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_QK[g][mh]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_QK[g + 8u][mh]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_Dt[g][ml]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_Dt[g][mh]);
                st_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
            }
            uint32_t vc0 = t_grp * 2u;
            uint32_t vc1 = vc0 + 1u;
            if (g < n_tok) {
                float eg = expf(s_gc[g]);
                float oi0 = (s_red[0][g][vc0] + s_red[1][g][vc0] + s_red[2][g][vc0] + s_red[3][g][vc0]) * eg;
                float oi1 = (s_red[0][g][vc1] + s_red[1][g][vc1] + s_red[2][g][vc1] + s_red[3][g][vc1]) * eg;
                float* dst = out + (static_cast<size_t>(t0 + g) * H + h) * 64u + v0;
                dst[vc0] = oi0 + d0;
                dst[vc1] = oi1 + d1;
            }
            if (g + 8u < n_tok) {
                float eg = expf(s_gc[g + 8u]);
                float oi2 = (s_red[0][g + 8u][vc0] + s_red[1][g + 8u][vc0] + s_red[2][g + 8u][vc0] + s_red[3][g + 8u][vc0]) * eg;
                float oi3 = (s_red[0][g + 8u][vc1] + s_red[1][g + 8u][vc1] + s_red[2][g + 8u][vc1] + s_red[3][g + 8u][vc1]) * eg;
                float* dst = out + (static_cast<size_t>(t0 + g + 8u) * H + h) * 64u + v0;
                dst[vc0] = oi2 + d2;
                dst[vc1] = oi3 + d3;
            }
        }
        {
            float decay_last = expf(s_gc[n_tok - 1u]);
            uint32_t k_wbase = wid * 32u;
            uint32_t vc0 = t_grp * 2u;
            uint32_t vc1 = vc0 + 1u;
            #pragma unroll
            for (uint32_t kt = 0u; kt < 2u; ++kt) {
                uint32_t k0 = k_wbase + kt * 16u;
                float ns0 = fmaf(s_S[vc0][k0 + g],      decay_last, su[kt][0]);
                float ns1 = fmaf(s_S[vc1][k0 + g],      decay_last, su[kt][1]);
                float ns2 = fmaf(s_S[vc0][k0 + g + 8u], decay_last, su[kt][2]);
                float ns3 = fmaf(s_S[vc1][k0 + g + 8u], decay_last, su[kt][3]);
                s_S[vc0][k0 + g]      = ns0;
                s_S[vc1][k0 + g]      = ns1;
                s_S[vc0][k0 + g + 8u] = ns2;
                s_S[vc1][k0 + g + 8u] = ns3;
                s_Sf16[vc0][k0 + g]      = __half_as_ushort(__float2half_rn(fminf(fmaxf(ns0, -65504.0f), 65504.0f)));
                s_Sf16[vc1][k0 + g]      = __half_as_ushort(__float2half_rn(fminf(fmaxf(ns1, -65504.0f), 65504.0f)));
                s_Sf16[vc0][k0 + g + 8u] = __half_as_ushort(__float2half_rn(fminf(fmaxf(ns2, -65504.0f), 65504.0f)));
                s_Sf16[vc1][k0 + g + 8u] = __half_as_ushort(__float2half_rn(fminf(fmaxf(ns3, -65504.0f), 65504.0f)));
            }
        }
        __syncthreads();
    }

    // Write final state S back to `state_out`.
    for (uint32_t idx = tid; idx < 8u * 32u; idx += 128u) {
        uint32_t v = idx >> 5;
        uint32_t d4 = idx & 31u;
        reinterpret_cast<float4*>(state_out)[(static_cast<size_t>(h) * 64u + v0 + v) * 32u + d4] =
            reinterpret_cast<const float4*>(s_S[v])[d4];
    }
}

struct GdpRollbackArgs {
    uint64_t state[32];
    uint64_t qkv[32];
    uint64_t a_raw[32];
    uint64_t b_raw[32];
    uint64_t a_log[32];
    uint64_t dt_bias[32];
    uint32_t n_layers;
    uint32_t _pad;
};

// Grid: (num_heads, 4, n_layers), Block: 128.
// Replays `rows` accepted tokens in-place on `state[li]` across up to 32 GDP layers in ONE launch.
extern "C" __global__ void smalltide_nemochonk_gdp_recurrent_rollback_batch_f32(
    GdpRollbackArgs a,
    uint32_t num_heads,
    uint32_t num_householder,
    float decay_lower_bound,
    uint32_t rows
) {
    uint32_t h = blockIdx.x;
    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t v0 = blockIdx.y * 16u + wid * 4u;
    uint32_t li = blockIdx.z;
    if (li >= a.n_layers || h >= num_heads || v0 + 3u >= 64u) return;

    float4* s4 = reinterpret_cast<float4*>(a.state[li]);
    const float* qkv_conv = reinterpret_cast<const float*>(a.qkv[li]);
    const float* a_raw = reinterpret_cast<const float*>(a.a_raw[li]);
    const float* b_raw = reinterpret_cast<const float*>(a.b_raw[li]);
    const float* a_log = reinterpret_cast<const float*>(a.a_log[li]);
    const float* dt_bias = reinterpret_cast<const float*>(a.dt_bias[li]);

    size_t head_v0 = static_cast<size_t>(h) * 64u + v0;
    float4 s0 = s4[(head_v0 + 0u) * 32u + lane];
    float4 s1 = s4[(head_v0 + 1u) * 32u + lane];
    float4 s2 = s4[(head_v0 + 2u) * 32u + lane];
    float4 s3 = s4[(head_v0 + 3u) * 32u + lane];

    float a_log_exp = expf(a_log[h]);
    float dt_b = dt_bias[h];

    size_t k_off_base = static_cast<size_t>(num_heads) * 128u;
    size_t v_off_base = k_off_base + static_cast<size_t>(num_heads) * num_householder * 128u;
    size_t qkv_stride = v_off_base + static_cast<size_t>(num_heads) * num_householder * 64u;
    size_t b_stride = static_cast<size_t>(num_heads) * num_householder;

    for (uint32_t t = 0u; t < rows; ++t) {
        const float* tok_qkv = qkv_conv + static_cast<size_t>(t) * qkv_stride;
        nc_gdp_step_block(
            s0, s1, s2, s3,
            tok_qkv,
            a_raw + static_cast<size_t>(t) * num_heads,
            b_raw + static_cast<size_t>(t) * b_stride,
            a_log_exp, dt_b, decay_lower_bound,
            num_heads, num_householder, h, v0, lane,
            k_off_base, v_off_base
        );
    }

    s4[(head_v0 + 0u) * 32u + lane] = s0;
    s4[(head_v0 + 1u) * 32u + lane] = s1;
    s4[(head_v0 + 2u) * 32u + lane] = s2;
    s4[(head_v0 + 3u) * 32u + lane] = s3;
}

// Grid: (ceil(rows * num_heads / 4), 1, 1), Block: 128 (1 warp per `(r, h)`).
// `norm_before_gate = False`: `m = o * silu(z)`, then `rmsnorm(m) * weight[h * head_dim + j]`.
extern "C" __global__ void smalltide_nemochonk_gdp_rmsnorm_gated_f32(
    float* __restrict__ out,
    const float* __restrict__ o_in,
    const float* __restrict__ z_gate,
    const float* __restrict__ weight,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t rows,
    float eps
) {
    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t rh = blockIdx.x * 4u + wid;
    uint32_t total = rows * num_heads;
    if (rh >= total) return;

    uint32_t h = rh % num_heads;
    size_t row_off = static_cast<size_t>(rh) * head_dim;
    const float* op = o_in + row_off;
    const float* zp = z_gate + row_off;
    const float* wp = weight + static_cast<size_t>(h) * head_dim;
    float* dp = out + row_off;

    if (head_dim <= 256u) {
        float wreg[8];
        uint32_t k = 0u;
        for (uint32_t j = lane; j < head_dim; j += 32u, ++k) {
            wreg[k] = __ldg(wp + j);
        }
        st_pdl_wait();
        float m[8];
        float sq = 0.0f;
        k = 0u;
        for (uint32_t j = lane; j < head_dim; j += 32u, ++k) {
            float mj = op[j] * nc_silu(zp[j]);
            m[k] = mj;
            sq = fmaf(mj, mj, sq);
        }
        float tot = wave32_sum(sq);
        float inv = rsqrtf(tot / static_cast<float>(head_dim) + eps);
        k = 0u;
        for (uint32_t j = lane; j < head_dim; j += 32u, ++k) {
            dp[j] = m[k] * inv * wreg[k];
        }
        return;
    }

    st_pdl_wait();
    float sq = 0.0f;
    for (uint32_t j = lane; j < head_dim; j += 32u) {
        float mj = op[j] * nc_silu(zp[j]);
        dp[j] = mj;
        sq = fmaf(mj, mj, sq);
    }
    float tot = wave32_sum(sq);
    float inv = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    for (uint32_t j = lane; j < head_dim; j += 32u) {
        dp[j] = dp[j] * inv * wp[j];
    }
}

// ---------------------------------------------------------------------------
// 4. LayerNorm & NoPE Sparse MQA + DSA Lightning Indexer
// ---------------------------------------------------------------------------

// Fast warp-per-row LayerNorm (`dim <= 128`): Grid = (ceil(rows / 4), 1, 1), Block: 128.
extern "C" __global__ void smalltide_nemochonk_layernorm_warp_f32(
    float* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    uint32_t rows,
    uint32_t dim,
    float eps
) {
    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t r = blockIdx.x * 4u + wid;
    if (r >= rows) return;

    size_t ro = static_cast<size_t>(r) * dim;
    const float* xp = x + ro;
    float* op = out + ro;

    float v[4];
    float sum = 0.0f;
    uint32_t cnt = 0u;
    for (uint32_t d = lane; d < dim; d += 32u, ++cnt) {
        float val = xp[d];
        v[cnt] = val;
        sum += val;
    }
    float mean = wave32_sum(sum) / static_cast<float>(dim);
    float vsq = 0.0f;
    for (uint32_t k = 0u; k < cnt; ++k) {
        float diff = v[k] - mean;
        v[k] = diff;
        vsq = fmaf(diff, diff, vsq);
    }
    float inv = rsqrtf(wave32_sum(vsq) / static_cast<float>(dim) + eps);
    cnt = 0u;
    for (uint32_t d = lane; d < dim; d += 32u, ++cnt) {
        op[d] = fmaf(v[cnt] * inv, weight[d], bias[d]);
    }
}

// Block-per-row LayerNorm (`dim > 128`, vectorized fast path for `dim <= 3072 && dim % 4 == 0`):
// Grid = (rows, 1, 1), Block = 256.
extern "C" __global__ void smalltide_nemochonk_layernorm_f32(
    float* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    uint32_t rows,
    uint32_t dim,
    float eps
) {
    uint32_t r = blockIdx.x;
    if (r >= rows) return;
    uint32_t tid = threadIdx.x;
    const float* xp = x + static_cast<size_t>(r) * dim;
    float* op = out + static_cast<size_t>(r) * dim;

    __shared__ float s_w[8];
    bool aligned4 = ((dim & 3u) == 0u)
        && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(weight) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(bias) & 15u) == 0u);

    if (aligned4 && dim <= 3072u) {
        uint32_t d4 = dim >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xp);
        const float4* w4 = reinterpret_cast<const float4*>(weight);
        const float4* b4 = reinterpret_cast<const float4*>(bias);
        float4* o4 = reinterpret_cast<float4*>(op);

        float4 vreg[3];
        float sum = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 3u; ++k) {
            uint32_t i = tid + k * 256u;
            if (i < d4) {
                float4 v = __ldg(x4 + i);
                vreg[k] = v;
                sum += (v.x + v.y) + (v.z + v.w);
            }
        }
        float mean = nc_block256_sum(sum, s_w) / static_cast<float>(dim);
        float vsq = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 3u; ++k) {
            uint32_t i = tid + k * 256u;
            if (i < d4) {
                float4 v = vreg[k];
                v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
                vreg[k] = v;
                vsq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, vsq))));
            }
        }
        float inv = rsqrtf(nc_block256_sum(vsq, s_w) / static_cast<float>(dim) + eps);
        #pragma unroll
        for (uint32_t k = 0u; k < 3u; ++k) {
            uint32_t i = tid + k * 256u;
            if (i < d4) {
                float4 wv = __ldg(w4 + i);
                float4 bv = __ldg(b4 + i);
                float4 v = vreg[k];
                o4[i] = make_float4(
                    fmaf(v.x * inv, wv.x, bv.x),
                    fmaf(v.y * inv, wv.y, bv.y),
                    fmaf(v.z * inv, wv.z, bv.z),
                    fmaf(v.w * inv, wv.w, bv.w)
                );
            }
        }
        return;
    }

    float sum = 0.0f;
    for (uint32_t d = tid; d < dim; d += blockDim.x) {
        sum += xp[d];
    }
    float mean = nc_block256_sum(sum, s_w) / static_cast<float>(dim);
    float vsq = 0.0f;
    for (uint32_t d = tid; d < dim; d += blockDim.x) {
        float diff = xp[d] - mean;
        vsq = fmaf(diff, diff, vsq);
    }
    float inv = rsqrtf(nc_block256_sum(vsq, s_w) / static_cast<float>(dim) + eps);
    for (uint32_t d = tid; d < dim; d += blockDim.x) {
        op[d] = fmaf((xp[d] - mean) * inv, weight[d], bias[d]);
    }
}

// Grid: (rows, 1, 1), Block: 256.
// Quantizes K & V `[rows, 256]` -> E4M3FN `[pool, 256]` + `fmaxf(amax / 448.0f, 1e-12f)` scales,
// AND LayerNorms `ik_raw [rows, 128]` -> FP16 `ik_cache [pool, 128]`. Page size = 64.
extern "C" __global__ void smalltide_nemochonk_dsa_kv_store_f32(
    uint8_t* __restrict__ k_cache,
    float* __restrict__ k_scales,
    uint8_t* __restrict__ v_cache,
    float* __restrict__ v_scales,
    uint16_t* __restrict__ ik_cache,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ ik_raw,
    const float* __restrict__ k_ln_w,
    const float* __restrict__ k_ln_b,
    const uint32_t* __restrict__ page_table,
    uint32_t pos0,
    uint32_t rows,
    float ln_eps
) {
    uint32_t r = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (r >= rows || tid >= 256u) return;
    st_pdl_wait();

    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t pos = pos0 + r;
    uint32_t phys_pos = nc_kv_phys(page_table, pos);

    float kv = k_in[static_cast<size_t>(r) * 256u + tid];
    float vv = v_in[static_cast<size_t>(r) * 256u + tid];

    __shared__ float s_kmax[8], s_vmax[8];
    __shared__ float s_kinv, s_vinv;
    float km = wave32_max(fabsf(kv));
    float vm = wave32_max(fabsf(vv));
    if (lane == 0u) {
        s_kmax[wid] = km;
        s_vmax[wid] = vm;
    }

    // Warp 0 concurrently LayerNorms `ik_raw[r, 0..128]` (4 floats per lane) and writes FP16 `ik_cache`.
    if (wid == 0u) {
        const float4* ik4 = reinterpret_cast<const float4*>(ik_raw + static_cast<size_t>(r) * 128u);
        const float4* lw4 = reinterpret_cast<const float4*>(k_ln_w);
        const float4* lb4 = reinterpret_cast<const float4*>(k_ln_b);
        float4 iv = __ldg(ik4 + lane);
        float mean = wave32_sum((iv.x + iv.y) + (iv.z + iv.w)) * (1.0f / 128.0f);
        iv.x -= mean; iv.y -= mean; iv.z -= mean; iv.w -= mean;
        float var = wave32_sum(fmaf(iv.x, iv.x, fmaf(iv.y, iv.y, fmaf(iv.z, iv.z, iv.w * iv.w)))) * (1.0f / 128.0f);
        float inv = rsqrtf(var + ln_eps);
        float4 lw = __ldg(lw4 + lane);
        float4 lb = __ldg(lb4 + lane);
        uint2* dst16 = reinterpret_cast<uint2*>(ik_cache + static_cast<size_t>(phys_pos) * 128u + lane * 4u);
        *dst16 = make_uint2(
            pack_f16x2_rn(fmaf(iv.x * inv, lw.x, lb.x), fmaf(iv.y * inv, lw.y, lb.y)),
            pack_f16x2_rn(fmaf(iv.z * inv, lw.z, lb.z), fmaf(iv.w * inv, lw.w, lb.w))
        );
    }

    __syncthreads();
    if (tid == 0u) {
        float kamax = 0.0f, vamax = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            kamax = fmaxf(kamax, s_kmax[w]);
            vamax = fmaxf(vamax, s_vmax[w]);
        }
        float ksc = fmaxf(kamax / 448.0f, 1e-12f);
        float vsc = fmaxf(vamax / 448.0f, 1e-12f);
        k_scales[phys_pos] = ksc;
        v_scales[phys_pos] = vsc;
        s_kinv = 1.0f / ksc;
        s_vinv = 1.0f / vsc;
    }
    __syncthreads();

    k_cache[static_cast<size_t>(phys_pos) * 256u + tid] = encode_fp8_e4m3fn(kv * s_kinv);
    v_cache[static_cast<size_t>(phys_pos) * 256u + tid] = encode_fp8_e4m3fn(vv * s_vinv);
}

// Grid: (ceil((pos0 + rows) / 32), rows, 1), Block: 256 (8 warps x 4 keys/warp = 32 keys/block).
extern "C" __global__ void smalltide_nemochonk_dsa_indexer_score_f32(
    float* __restrict__ scores_scratch,
    const float* __restrict__ q_idx,
    const float* __restrict__ w_idx_raw,
    const uint16_t* __restrict__ ik_cache,
    const uint32_t* __restrict__ page_table,
    uint32_t pos0,
    uint32_t rows,
    uint32_t score_stride,
    uint32_t topk
) {
    uint32_t r = blockIdx.y;
    if (r >= rows) return;
    uint32_t pos = pos0 + r;
    if (pos + 1u <= topk) return;

    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t s_base = blockIdx.x * 32u + wid * 4u;
    if (s_base > pos) return;

    const float4* q4 = reinterpret_cast<const float4*>(q_idx + static_cast<size_t>(r) * (4u * 128u));
    float4 q0 = __ldg(q4 + 0u * 32u + lane);
    float4 q1 = __ldg(q4 + 1u * 32u + lane);
    float4 q2 = __ldg(q4 + 2u * 32u + lane);
    float4 q3 = __ldg(q4 + 3u * 32u + lane);

    const float inv_sqrt_512 = 0.04419417382415922f;
    const float* wp = w_idx_raw + static_cast<size_t>(r) * 4u;
    float w0 = __ldg(wp + 0u) * inv_sqrt_512;
    float w1 = __ldg(wp + 1u) * inv_sqrt_512;
    float w2 = __ldg(wp + 2u) * inv_sqrt_512;
    float w3 = __ldg(wp + 3u) * inv_sqrt_512;

    float* dst = scores_scratch + static_cast<size_t>(r) * score_stride;
    for (uint32_t j = 0u; j < 4u; ++j) {
        uint32_t s = s_base + j;
        if (s > pos) break;
        uint32_t phys_s = nc_kv_phys(page_table, s);
        uint2 kv16 = __ldg(reinterpret_cast<const uint2*>(ik_cache + static_cast<size_t>(phys_s) * 128u) + lane);
        float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&kv16.x));
        float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&kv16.y));

        float d0 = wave32_sum(fmaf(q0.x, f01.x, fmaf(q0.y, f01.y, fmaf(q0.z, f23.x, q0.w * f23.y))));
        float d1 = wave32_sum(fmaf(q1.x, f01.x, fmaf(q1.y, f01.y, fmaf(q1.z, f23.x, q1.w * f23.y))));
        float d2 = wave32_sum(fmaf(q2.x, f01.x, fmaf(q2.y, f01.y, fmaf(q2.z, f23.x, q2.w * f23.y))));
        float d3 = wave32_sum(fmaf(q3.x, f01.x, fmaf(q3.y, f01.y, fmaf(q3.z, f23.x, q3.w * f23.y))));

        if (lane == 0u) {
            float sc = fmaf(w0, fmaxf(d0, 0.0f), fmaf(w1, fmaxf(d1, 0.0f), fmaf(w2, fmaxf(d2, 0.0f), w3 * fmaxf(d3, 0.0f))));
            dst[s] = sc;
        }
    }
}

// Prefill: 128 keys x 8 query rows per CTA, 16 keys per warp. Reuse each FP16
// index key across all eight rows and four heads. The score layout and causal
// bounds are identical to the scalar path, including batches crossing topk.
extern "C" __global__ void smalltide_nemochonk_dsa_indexer_score_mma_f32(
    float* __restrict__ scores_scratch,
    const float* __restrict__ q_idx,
    const float* __restrict__ w_idx_raw,
    const uint16_t* __restrict__ ik_cache,
    const uint32_t* __restrict__ page_table,
    uint32_t pos0,
    uint32_t rows,
    uint32_t score_stride,
    uint32_t topk
) {
    const uint32_t r0 = blockIdx.y * 8u;
    const uint32_t end = pos0 + min(rows, r0 + 8u);
    if (end <= topk || blockIdx.x * 128u >= end) return;

    // Pack each FP32 query as a half plus a half residual. Rounding only once
    // to half can change close top-k decisions. Both terms accumulate in FP32.
    // [head][32-channel chunk][query][lane within a group of four]
    __shared__ uint4 q_hi[4][4][8][4];
    __shared__ uint4 q_lo[4][4][8][4];
    const uint32_t tid = threadIdx.x;
    const uint32_t g = (tid >> 2) & 7u;
    const uint32_t t = tid & 3u;
    const uint32_t chunk = (tid >> 5) & 3u;
    #pragma unroll
    for (uint32_t h = tid >> 7; h < 4; h += 2) {
        uint4 hi = {}, lo = {};
        if (r0 + g < rows) {
            const float* src = q_idx + ((r0 + g) * 4 + h) * 128 + chunk * 32 + t * 8;
            const float4 a = *reinterpret_cast<const float4*>(src);
            const float4 b = *reinterpret_cast<const float4*>(src + 4);
            hi = make_uint4(pack_f16x2_rn(a.x, a.y), pack_f16x2_rn(a.z, a.w),
                            pack_f16x2_rn(b.x, b.y), pack_f16x2_rn(b.z, b.w));
            const float2 x = __half22float2(*reinterpret_cast<const half2*>(&hi.x));
            const float2 y = __half22float2(*reinterpret_cast<const half2*>(&hi.y));
            const float2 z = __half22float2(*reinterpret_cast<const half2*>(&hi.z));
            const float2 w = __half22float2(*reinterpret_cast<const half2*>(&hi.w));
            lo = make_uint4(pack_f16x2_rn(a.x - x.x, a.y - x.y), pack_f16x2_rn(a.z - y.x, a.w - y.y),
                            pack_f16x2_rn(b.x - z.x, b.y - z.y), pack_f16x2_rn(b.z - w.x, b.w - w.y));
        }
        q_hi[h][chunk][g][t] = hi;
        q_lo[h][chunk][g][t] = lo;
    }
    __syncthreads();

    const uint32_t base = blockIdx.x * 128u + (tid >> 5) * 16u;
    if (base >= end) return;
    // A 16-key tile never straddles a 64-token page. Clamp padded loads
    // within the final tile and predicate the corresponding stores below.
    const uint32_t phys = nc_kv_phys(page_table, base);
    const uint4* keys = reinterpret_cast<const uint4*>(ik_cache) + phys * 16u;
    const uint32_t k0 = min(g, end - base - 1u);
    const uint32_t k1 = min(g + 8u, end - base - 1u);
    float dots[4][4] = {};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        // Lane t owns eight adjacent channels. Apply the same permutation
        // to K and Q so both operands can use 128-bit vector loads.
        const uint4 a = keys[k0 * 16 + i * 4 + t];
        const uint4 b = keys[k1 * 16 + i * 4 + t];
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            float* d = dots[h];
            #pragma unroll
            for (int part = 0; part < 2; ++part) {
                const uint4 q = part ? q_hi[h][i][g][t] : q_lo[h][i][g][t];
                st_mma_m16n8k16_f16(d[0], d[1], d[2], d[3], a.x, b.x, a.y, b.y,
                                     q.x, q.y, d[0], d[1], d[2], d[3]);
                st_mma_m16n8k16_f16(d[0], d[1], d[2], d[3], a.z, b.z, a.w, b.w,
                                     q.z, q.w, d[0], d[1], d[2], d[3]);
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const uint32_t r = r0 + t * 2 + j;
        if (r >= rows || pos0 + r + 1u <= topk) continue;
        const float4 w = reinterpret_cast<const float4*>(w_idx_raw)[r];
        const float scale = 0.04419417382415922f;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t s = base + g + i * 8;
            if (s > pos0 + r) continue;
            const int c = i * 2 + j;
            scores_scratch[static_cast<size_t>(r) * score_stride + s] =
                fmaf(w.x * scale, fmaxf(dots[0][c], 0.0f),
                fmaf(w.y * scale, fmaxf(dots[1][c], 0.0f),
                fmaf(w.z * scale, fmaxf(dots[2][c], 0.0f),
                     w.w * scale * fmaxf(dots[3][c], 0.0f))));
        }
    }
}

// Exact MSB radix selection with one 1024-thread block per row. Each warp builds its own
// histogram to avoid serializing the whole block on common exponent bytes.
extern "C" __global__ __launch_bounds__(1024) void smalltide_nemochonk_dsa_indexer_topk_1024_f32(
    uint32_t* __restrict__ topk_indices_out,
    const float* __restrict__ scores_scratch,
    uint32_t pos0,
    uint32_t rows,
    uint32_t score_stride,
    uint32_t topk
) {
    const uint32_t r = blockIdx.x;
    const uint32_t n = pos0 + r + 1u;
    if (r >= rows || topk == 0 || n <= topk) return;
    const float* sc = scores_scratch + static_cast<size_t>(r) * score_stride;
    uint32_t* dst = topk_indices_out + static_cast<size_t>(r) * topk;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    __shared__ uint32_t hist[32][256];
    __shared__ uint32_t totals[8];
    __shared__ uint32_t prefix, remaining, greater, equal;
    if (tid == 0) {
        prefix = 0;
        remaining = topk;
        greater = equal = 0;
    }
    __syncthreads();

    #pragma unroll 1
    for (int shift = 24; shift >= 0; shift -= 8) {
        const uint32_t target = remaining;
        const uint32_t key_prefix = prefix;
        const uint32_t mask = 0xffffff00u << shift;
        #pragma unroll
        for (int b = 0; b < 256; b += 32) hist[warp][b + lane] = 0;
        __syncwarp();
        #pragma unroll 4
        for (uint32_t s = tid; s < n; s += 1024) {
            const uint32_t key = nc_float_to_asc_u32(sc[s]);
            if ((key & mask) == key_prefix) {
                atomicAdd(&hist[warp][(key >> shift) & 255u], 1u);
            }
        }
        __syncthreads();

        // Descending inclusive scan within each 32-bin group, then add the
        // totals of higher groups. Exactly one bin contains the target rank.
        uint32_t count = 0, sum = 0;
        if (tid < 256) {
            #pragma unroll
            for (int w = 0; w < 32; ++w) count += hist[w][tid];
            sum = count;
            #pragma unroll
            for (int d = 1; d < 32; d *= 2) {
                const uint32_t other = __shfl_down_sync(0xffffffffu, sum, d);
                if (lane + d < 32) sum += other;
            }
            if (lane == 0) totals[warp] = sum;
        }
        __syncthreads();
        if (tid < 256) {
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (w > warp) sum += totals[w];
            }
            if (sum >= target && sum - count < target) {
                prefix = key_prefix | (tid << shift);
                remaining = target - (sum - count);
            }
        }
        __syncthreads();
    }

    // remaining is now the exact number of threshold ties needed. Fill
    // disjoint output ranges so a tie can never displace a higher score.
    const uint32_t threshold = prefix;
    const uint32_t split = topk - remaining;
    #pragma unroll 4
    for (uint32_t s = tid; s < n; s += 1024) {
        const uint32_t key = nc_float_to_asc_u32(sc[s]);
        if (key > threshold) dst[atomicAdd(&greater, 1u)] = s;
        if (key == threshold) {
            const uint32_t i = split + atomicAdd(&equal, 1u);
            if (i < topk) dst[i] = s;
        }
    }
}

// Sparse/Dense NoPE MQA Attention (`n_q_heads` multiple of 16, `n_kv_heads = 1`, `head_dim = 256`, scale = 1/16).
// Loads K & V ONCE for all 16 Q heads sharing 1 KV head; executes `Q@K^T` and `P@V` on FP16 Tensor Cores.
// Grid: (rows, n_q_heads / 16, num_splits), Block: 128 (4 warps; warp w owns output dims w*64..+64).
extern "C" __global__ void smalltide_nemochonk_dsa_mqa_attn_wmma_f32(
    float* __restrict__ out,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_cache,
    const float* __restrict__ v_scales,
    const uint32_t* __restrict__ page_table,
    const uint32_t* __restrict__ topk_indices,
    uint32_t n_q_heads,
    uint32_t pos0,
    uint32_t rows,
    uint32_t topk,
    uint32_t num_splits
) {
    st_pdl_wait();
    uint32_t r = blockIdx.x;
    uint32_t h_base = blockIdx.y * 16u;
    uint32_t sp = blockIdx.z;
    if (r >= rows || h_base >= n_q_heads || sp >= num_splits) return;

    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t g = lane >> 2;
    uint32_t t_grp = lane & 3u;
    uint32_t d_base = wid * 64u;

    uint32_t pos = pos0 + r;
    bool is_sparse = (topk_indices != nullptr) && (pos + 1u > topk);
    uint32_t n_keys = is_sparse ? topk : (pos + 1u);
    uint32_t n_tiles = (n_keys + 31u) >> 5;
    uint32_t tiles_per_sp = (n_tiles + num_splits - 1u) / num_splits;
    uint32_t tile_start = sp * tiles_per_sp;
    uint32_t tile_end = min(tile_start + tiles_per_sp, n_tiles);

    if (tile_start >= tile_end) {
        if (num_splits > 1u && tid < 16u && (h_base + tid) < n_q_heads) {
            size_t pidx = (static_cast<size_t>(r) * n_q_heads + (h_base + tid)) * num_splits + sp;
            part_m[pidx] = -3.4028234e38f;
            part_l[pidx] = 0.0f;
        }
        return;
    }

    __shared__ uint16_t s_q[16][256 + 8];
    __shared__ uint16_t s_kv[32][256 + 8];
    __shared__ uint32_t s_phys[32];
    __shared__ float s_ksc[32];
    __shared__ float s_vsc[32];
    __shared__ float s_part[4][16][32];
    __shared__ uint16_t s_p[16][32 + 8];
    __shared__ float s_rmax[16];
    __shared__ float s_rsum[16];
    __shared__ float s_alpha[16];

    // Load Q[r, h_base..+16, 0..256] into s_q (8 float4/thread -> FP16)
    {
        uint32_t h_local = tid >> 3;
        uint32_t col0 = (tid & 7u) * 32u;
        bool valid_h = (h_base + h_local) < n_q_heads;
        const float4* q4 = reinterpret_cast<const float4*>(
            q + (static_cast<size_t>(r) * n_q_heads + (valid_h ? (h_base + h_local) : 0u)) * 256u + col0
        );
        uint2* sq2 = reinterpret_cast<uint2*>(&s_q[h_local][col0]);
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            float4 v = valid_h ? __ldg(q4 + i) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            sq2[i] = make_uint2(
                pack_f16x2_rn(fminf(fmaxf(v.x, -65504.0f), 65504.0f), fminf(fmaxf(v.y, -65504.0f), 65504.0f)),
                pack_f16x2_rn(fminf(fmaxf(v.z, -65504.0f), 65504.0f), fminf(fmaxf(v.w, -65504.0f), 65504.0f))
            );
        }
    }
    if (tid < 16u) {
        s_rmax[tid] = -3.4028234e38f;
        s_rsum[tid] = 0.0f;
    }

    MmaTile16x16 o_acc[4];
    #pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) o_acc[nt] = mma_zero();

    const uint32_t* topk_row = is_sparse ? (topk_indices + static_cast<size_t>(r) * topk) : nullptr;
    __syncthreads();

    uint32_t kv_row = tid >> 2;
    uint32_t kv_col0 = (tid & 3u) * 64u;
    uint32_t k_off_lo = t_grp << 1;
    uint32_t k_off_hi = k_off_lo + 8u;
    uint32_t sc_c0 = t_grp << 1;
    uint32_t sc_c1 = sc_c0 + 1u;
    uint32_t sc_c2 = sc_c0 + 8u;
    uint32_t sc_c3 = sc_c2 + 1u;

    for (uint32_t kt = tile_start; kt < tile_end; ++kt) {
        uint32_t i0 = kt << 5;
        if (tid < 32u) {
            uint32_t ki = i0 + tid;
            if (ki < n_keys) {
                uint32_t kv_pos = is_sparse ? topk_row[ki] : ki;
                uint32_t phys = nc_kv_phys(page_table, kv_pos);
                s_phys[tid] = phys;
                s_ksc[tid] = __ldg(k_scales + phys);
                s_vsc[tid] = __ldg(v_scales + phys);
            } else {
                s_phys[tid] = 0xFFFFFFFFu;
                s_ksc[tid] = 0.0f;
                s_vsc[tid] = 0.0f;
            }
        }
        __syncthreads();

        // Decode 32 K tokens into s_kv (unscaled E4M3 -> exact FP16)
        {
            uint32_t phys = s_phys[kv_row];
            uint2* dst2 = reinterpret_cast<uint2*>(&s_kv[kv_row][kv_col0]);
            if (phys == 0xFFFFFFFFu) {
                uint2 z = make_uint2(0u, 0u);
                #pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) dst2[i] = z;
            } else {
                const uint4* src4 = reinterpret_cast<const uint4*>(k_cache + static_cast<size_t>(phys) * 256u + kv_col0);
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    uint4 w = __ldg(src4 + i);
                    dst2[i * 4u + 0u] = make_uint2(
                        decode_fp8x2_half2_bits(static_cast<uint16_t>(w.x & 0xFFFFu)),
                        decode_fp8x2_half2_bits(static_cast<uint16_t>(w.x >> 16))
                    );
                    dst2[i * 4u + 1u] = make_uint2(
                        decode_fp8x2_half2_bits(static_cast<uint16_t>(w.y & 0xFFFFu)),
                        decode_fp8x2_half2_bits(static_cast<uint16_t>(w.y >> 16))
                    );
                    dst2[i * 4u + 2u] = make_uint2(
                        decode_fp8x2_half2_bits(static_cast<uint16_t>(w.z & 0xFFFFu)),
                        decode_fp8x2_half2_bits(static_cast<uint16_t>(w.z >> 16))
                    );
                    dst2[i * 4u + 3u] = make_uint2(
                        decode_fp8x2_half2_bits(static_cast<uint16_t>(w.w & 0xFFFFu)),
                        decode_fp8x2_half2_bits(static_cast<uint16_t>(w.w >> 16))
                    );
                }
            }
        }
        __syncthreads();

        // Q @ K^T for warp's 64 head dims across 2 N-tiles (keys 0..15, 16..31)
        MmaTile16x16 s_tile0 = mma_zero();
        MmaTile16x16 s_tile1 = mma_zero();
        #pragma unroll
        for (uint32_t dk = 0u; dk < 64u; dk += 16u) {
            uint32_t kl = d_base + dk + k_off_lo;
            uint32_t kh = d_base + dk + k_off_hi;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[g][kl]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[g + 8u][kl]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[g][kh]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[g + 8u][kh]);

            uint32_t b0_lo0 = *reinterpret_cast<const uint32_t*>(&s_kv[g][kl]);
            uint32_t b1_lo0 = *reinterpret_cast<const uint32_t*>(&s_kv[g][kh]);
            uint32_t b0_hi0 = *reinterpret_cast<const uint32_t*>(&s_kv[g + 8u][kl]);
            uint32_t b1_hi0 = *reinterpret_cast<const uint32_t*>(&s_kv[g + 8u][kh]);
            st_mma_16x16x16_f16(s_tile0, a0, a1, a2, a3, b0_lo0, b1_lo0, b0_hi0, b1_hi0);

            uint32_t b0_lo1 = *reinterpret_cast<const uint32_t*>(&s_kv[16u + g][kl]);
            uint32_t b1_lo1 = *reinterpret_cast<const uint32_t*>(&s_kv[16u + g][kh]);
            uint32_t b0_hi1 = *reinterpret_cast<const uint32_t*>(&s_kv[16u + g + 8u][kl]);
            uint32_t b1_hi1 = *reinterpret_cast<const uint32_t*>(&s_kv[16u + g + 8u][kh]);
            st_mma_16x16x16_f16(s_tile1, a0, a1, a2, a3, b0_lo1, b1_lo1, b0_hi1, b1_hi1);
        }
        s_part[wid][g][sc_c0] = s_tile0.v[0];
        s_part[wid][g][sc_c1] = s_tile0.v[1];
        s_part[wid][g][sc_c2] = s_tile0.v[4];
        s_part[wid][g][sc_c3] = s_tile0.v[5];
        s_part[wid][g + 8u][sc_c0] = s_tile0.v[2];
        s_part[wid][g + 8u][sc_c1] = s_tile0.v[3];
        s_part[wid][g + 8u][sc_c2] = s_tile0.v[6];
        s_part[wid][g + 8u][sc_c3] = s_tile0.v[7];

        s_part[wid][g][16u + sc_c0] = s_tile1.v[0];
        s_part[wid][g][16u + sc_c1] = s_tile1.v[1];
        s_part[wid][g][16u + sc_c2] = s_tile1.v[4];
        s_part[wid][g][16u + sc_c3] = s_tile1.v[5];
        s_part[wid][g + 8u][16u + sc_c0] = s_tile1.v[2];
        s_part[wid][g + 8u][16u + sc_c1] = s_tile1.v[3];
        s_part[wid][g + 8u][16u + sc_c2] = s_tile1.v[6];
        s_part[wid][g + 8u][16u + sc_c3] = s_tile1.v[7];
        __syncthreads();

        // Online softmax across 32 keys for heads 0..15 using ALL 128 threads (4 warps x 4 heads/warp, 1 lane/key!).
        {
            uint32_t h_base_w = wid * 4u;
            bool valid_k = (s_phys[lane] != 0xFFFFFFFFu);
            float ksc_lane = valid_k ? (s_ksc[lane] * 0.0625f) : 0.0f;
            #pragma unroll
            for (uint32_t hi = 0u; hi < 4u; ++hi) {
                uint32_t hq = h_base_w + hi;
                float s = -3.4028234e38f;
                if (valid_k) {
                    float raw = s_part[0][hq][lane] + s_part[1][hq][lane] + s_part[2][hq][lane] + s_part[3][hq][lane];
                    s = raw * ksc_lane;
                }
                float tile_max = nc_wave32_max(s);
                float old_max = s_rmax[hq];
                float new_max = fmaxf(old_max, tile_max);
                float alpha = (old_max > -1e37f) ? expf(old_max - new_max) : 0.0f;
                float p = (s > -1e37f) ? expf(s - new_max) : 0.0f;
                float rsum = wave32_sum(p);
                s_p[hq][lane] = __half_as_ushort(__float2half_rn(p));
                if (lane == 0u) {
                    s_rmax[hq] = new_max;
                    s_rsum[hq] = fmaf(s_rsum[hq], alpha, rsum);
                    s_alpha[hq] = alpha;
                }
            }
        }
        __syncthreads();

        // Decode 32 V tokens (FP8 -> half2 * hvsc directly, zero FP32 round-trip!) into s_kv.
        {
            uint32_t phys = s_phys[kv_row];
            uint2* dst2 = reinterpret_cast<uint2*>(&s_kv[kv_row][kv_col0]);
            if (phys == 0xFFFFFFFFu) {
                uint2 z = make_uint2(0u, 0u);
                #pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) dst2[i] = z;
            } else {
                half2 hvsc = __float2half2_rn(s_vsc[kv_row]);
                const uint4* src4 = reinterpret_cast<const uint4*>(v_cache + static_cast<size_t>(phys) * 256u + kv_col0);
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    uint4 w = __ldg(src4 + i);
                    uint32_t ww[4] = {w.x, w.y, w.z, w.w};
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        half2 h0 = __hmul2(decode_fp8x2_half2(static_cast<uint16_t>(ww[j] & 0xFFFFu)), hvsc);
                        half2 h1 = __hmul2(decode_fp8x2_half2(static_cast<uint16_t>(ww[j] >> 16)), hvsc);
                        dst2[i * 4u + j] = make_uint2(
                            *reinterpret_cast<const uint32_t*>(&h0),
                            *reinterpret_cast<const uint32_t*>(&h1)
                        );
                    }
                }
            }
        }
        __syncthreads();

        // Rescale O and compute P @ V over 2 K-tiles (keys 0..15, 16..31) with hardware `ldmatrix.x4.trans`!
        float al_a = s_alpha[g];
        float al_b = s_alpha[g + 8u];
        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            o_acc[nt].v[0] *= al_a; o_acc[nt].v[1] *= al_a; o_acc[nt].v[4] *= al_a; o_acc[nt].v[5] *= al_a;
            o_acc[nt].v[2] *= al_b; o_acc[nt].v[3] *= al_b; o_acc[nt].v[6] *= al_b; o_acc[nt].v[7] *= al_b;
        }
        uint32_t ld_mat = lane >> 3;
        uint32_t ld_row = lane & 7u;
        for (uint32_t kp = 0u; kp < 32u; kp += 16u) {
            uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[g][kp + k_off_lo]);
            uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8u][kp + k_off_lo]);
            uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[g][kp + k_off_hi]);
            uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8u][kp + k_off_hi]);
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                uint32_t col_base = d_base + (nt << 4);
                // `ldmatrix.m8n8.x4.trans` over 16 rows (kp..kp+15) x 16 cols (col_base..col_base+15):
                // mat 0: kp[0..7],  col[0..7]  -> b0_lo
                // mat 1: kp[8..15], col[0..7]  -> b1_lo
                // mat 2: kp[0..7],  col[8..15] -> b0_hi
                // mat 3: kp[8..15], col[8..15] -> b1_hi
                uint32_t sm_r = kp + ((ld_mat & 1u) * 8u) + ld_row;
                uint32_t sm_c = col_base + ((ld_mat >> 1) * 8u);
                uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
                nc_ldmatrix_x4_trans(b0_lo, b1_lo, b0_hi, b1_hi, &s_kv[sm_r][sm_c]);
                st_mma_16x16x16_f16(o_acc[nt], pa0, pa1, pa2, pa3, b0_lo, b1_lo, b0_hi, b1_hi);
            }
        }
        __syncthreads();
    }

    if (num_splits > 1u) {
        if (tid < 16u && (h_base + tid) < n_q_heads) {
            size_t pidx = (static_cast<size_t>(r) * n_q_heads + (h_base + tid)) * num_splits + sp;
            part_m[pidx] = s_rmax[tid];
            part_l[pidx] = s_rsum[tid];
        }
        if ((h_base + g) < n_q_heads) {
            size_t pidx = (static_cast<size_t>(r) * n_q_heads + (h_base + g)) * num_splits + sp;
            float* dst_a = part_o + pidx * 256u + d_base;
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                uint32_t off = nt << 4;
                dst_a[off + sc_c0] = o_acc[nt].v[0];
                dst_a[off + sc_c1] = o_acc[nt].v[1];
                dst_a[off + sc_c2] = o_acc[nt].v[4];
                dst_a[off + sc_c3] = o_acc[nt].v[5];
            }
        }
        if ((h_base + g + 8u) < n_q_heads) {
            size_t pidx = (static_cast<size_t>(r) * n_q_heads + (h_base + g + 8u)) * num_splits + sp;
            float* dst_b = part_o + pidx * 256u + d_base;
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                uint32_t off = nt << 4;
                dst_b[off + sc_c0] = o_acc[nt].v[2];
                dst_b[off + sc_c1] = o_acc[nt].v[3];
                dst_b[off + sc_c2] = o_acc[nt].v[6];
                dst_b[off + sc_c3] = o_acc[nt].v[7];
            }
        }
    } else {
        float inv_a = (s_rsum[g] > 0.0f) ? (1.0f / s_rsum[g]) : 0.0f;
        float inv_b = (s_rsum[g + 8u] > 0.0f) ? (1.0f / s_rsum[g + 8u]) : 0.0f;
        if ((h_base + g) < n_q_heads) {
            float* dst_a = out + (static_cast<size_t>(r) * n_q_heads + (h_base + g)) * 256u + d_base;
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                uint32_t off = nt << 4;
                dst_a[off + sc_c0] = o_acc[nt].v[0] * inv_a;
                dst_a[off + sc_c1] = o_acc[nt].v[1] * inv_a;
                dst_a[off + sc_c2] = o_acc[nt].v[4] * inv_a;
                dst_a[off + sc_c3] = o_acc[nt].v[5] * inv_a;
            }
        }
        if ((h_base + g + 8u) < n_q_heads) {
            float* dst_b = out + (static_cast<size_t>(r) * n_q_heads + (h_base + g + 8u)) * 256u + d_base;
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                uint32_t off = nt << 4;
                dst_b[off + sc_c0] = o_acc[nt].v[2] * inv_b;
                dst_b[off + sc_c1] = o_acc[nt].v[3] * inv_b;
                dst_b[off + sc_c2] = o_acc[nt].v[6] * inv_b;
                dst_b[off + sc_c3] = o_acc[nt].v[7] * inv_b;
            }
        }
    }
}

// Grid: (n_q_heads, rows, 1), Block: 64 (each thread handles 4 dims of head_dim=256).
extern "C" __global__ void smalltide_nemochonk_dsa_mqa_attn_reduce_f32(
    float* __restrict__ out,
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    uint32_t n_q_heads,
    uint32_t rows,
    uint32_t num_splits
) {
    uint32_t h = blockIdx.x;
    uint32_t r = blockIdx.y;
    uint32_t tid = threadIdx.x;
    if (h >= n_q_heads || r >= rows || tid >= 64u) return;
    st_pdl_wait();

    __shared__ float s_sc[128];
    __shared__ float s_inv;

    size_t base = (static_cast<size_t>(r) * n_q_heads + h) * num_splits;
    if (tid == 0u) {
        float gmax = -3.4028234e38f;
        for (uint32_t sp = 0u; sp < num_splits; ++sp) {
            if (part_l[base + sp] > 0.0f) {
                gmax = fmaxf(gmax, part_m[base + sp]);
            }
        }
        float gsum = 0.0f;
        for (uint32_t sp = 0u; sp < num_splits; ++sp) {
            float l = part_l[base + sp];
            if (l > 0.0f) {
                float sc = expf(part_m[base + sp] - gmax);
                s_sc[sp] = sc;
                gsum = fmaf(l, sc, gsum);
            } else {
                s_sc[sp] = 0.0f;
            }
        }
        s_inv = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
    }
    __syncthreads();

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t sp = 0u; sp < num_splits; ++sp) {
        float sc = s_sc[sp];
        if (sc > 0.0f) {
            float4 ov = reinterpret_cast<const float4*>(part_o + (base + sp) * 256u)[tid];
            acc.x = fmaf(ov.x, sc, acc.x);
            acc.y = fmaf(ov.y, sc, acc.y);
            acc.z = fmaf(ov.z, sc, acc.z);
            acc.w = fmaf(ov.w, sc, acc.w);
        }
    }
    float inv = s_inv;
    reinterpret_cast<float4*>(out + (static_cast<size_t>(r) * n_q_heads + h) * 256u)[tid] = make_float4(
        acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv
    );
}

// ---------------------------------------------------------------------------
// 5. 512-Expert Top-10 Router + Mapped Doorbell + Native MXFP4 Grouped MoE + Reduce/Norm
// ---------------------------------------------------------------------------

// Grid: (ceil(rows / 4), 1, 1), Block: 128 (4 warps, 1 warp/row).
// `route` stride = 20 u32 words (`[0..10]` IDs, `[10..20]` f32 weights).
extern "C" __global__ void smalltide_nemochonk_router_topk10_f32(
    uint32_t* __restrict__ route,
    const float* __restrict__ logits,
    const float* __restrict__ router_biases,
    float routed_scale,
    uint32_t bias_in_logit_space,
    uint32_t num_experts,
    uint32_t rows
) {
    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t r = blockIdx.x * 4u + wid;
    if (r >= rows || num_experts > 1024u) return;

    float my_s[32];
    float my_sel[32];
    uint32_t cnt = 0u;
    const float* lr = logits + static_cast<size_t>(r) * num_experts;
    for (uint32_t e = lane; e < num_experts; e += 32u, ++cnt) {
        float lv = __ldg(lr + e);
        float sv = 1.0f / (1.0f + expf(-lv));
        float bv = __ldg(router_biases + e);
        my_s[cnt] = sv;
        my_sel[cnt] = (bias_in_logit_space != 0u) ? (lv + bv) : (sv + bv);
    }

    uint32_t picked_id = 0u;
    float picked_s = 0.0f;
    float sum_s = 0.0f;

    #pragma unroll
    for (uint32_t k = 0u; k < 10u; ++k) {
        float best_c = -3.4028234e38f;
        uint32_t best_e = 0xFFFFFFFFu;
        float best_s = 0.0f;
        uint32_t best_j = 0u;
        for (uint32_t j = 0u; j < cnt; ++j) {
            float c = my_sel[j];
            if (c > best_c) {
                best_c = c;
                best_e = lane + j * 32u;
                best_s = my_s[j];
                best_j = j;
            }
        }
        #pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) {
            float oc = __shfl_xor_sync(0xFFFFFFFFu, best_c, off);
            uint32_t oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
            float os = __shfl_xor_sync(0xFFFFFFFFu, best_s, off);
            if (oc > best_c || (oc == best_c && oe < best_e)) {
                best_c = oc;
                best_e = oe;
                best_s = os;
            }
        }
        if ((best_e & 31u) == lane && best_j < cnt && (lane + best_j * 32u) == best_e) {
            my_sel[best_j] = -3.4028234e38f;
        }
        if (lane == k) {
            picked_id = best_e;
            picked_s = best_s;
        }
        sum_s += best_s;
    }

    if (lane < 10u) {
        float scale = routed_scale / fmaxf(sum_s, 1e-20f);
        uint32_t* dst = route + static_cast<size_t>(r) * 20u;
        dst[lane] = picked_id;
        reinterpret_cast<float*>(dst + 10u)[lane] = picked_s * scale;
    }
}

// Partition by unique expert across the whole decode batch. The merged table is
// private to this layer, so a rescued slab never becomes a persistent cache hit.
extern "C" __global__ void smalltide_nemochonk_plan_rescue(
    uint32_t* merged, uint64_t* plan, const uint32_t* route,
    const uint32_t* resident, const uint64_t* host_slabs,
    uint32_t rows, uint32_t first_slot, uint32_t capacity, uint32_t percent
) {
    const uint32_t tid = threadIdx.x;
    __shared__ uint32_t ids[80];
    __shared__ uint64_t src[80];
    __shared__ uint32_t count;
    merged[tid] = resident[tid];
    if (tid < rows * 10u) {
        uint32_t e = route[(tid / 10u) * 20u + tid % 10u];
        ids[tid] = e;
        src[tid] = (e < 512u && resident[e] == 0xFFFFFFFFu) ? host_slabs[e] : 0;
    }
    if (tid == 0u) count = 0;
    __syncthreads();

    // Count only the first occurrence of each eligible expert, then distribute
    // in route order. All occurrences must go to the same device.
    bool unique = tid < rows * 10u && src[tid] != 0;
    if (unique) {
        for (uint32_t i = 0; i < tid; ++i) {
            if (ids[i] == ids[tid]) { unique = false; break; }
        }
    }
    __shared__ uint32_t masks[3];
    if (tid < 96u) {
        uint32_t mask = __ballot_sync(0xFFFFFFFFu, unique);
        if ((tid & 31u) == 0u) {
            masks[tid >> 5] = mask;
            atomicAdd(&count, __popc(mask));
        }
    }
    __syncthreads();
    uint32_t n = min(capacity, count * percent / 100u);
    if (tid == 0u) plan[0] = n;
    if (unique) {
        uint32_t rank = __popc(masks[tid >> 5] & ((1u << (tid & 31u)) - 1u));
        if (tid >= 32u) rank += __popc(masks[0]);
        if (tid >= 64u) rank += __popc(masks[1]);
        if (rank < n) {
            plan[rank + 1] = src[tid];
            merged[ids[tid]] = first_slot + rank;
        }
    }
}

// Run on the copy stream alongside the mixer. Limit the grid so the mixer
// can run concurrently. Source pointers are device mappings of pinned RAM.
extern "C" __global__ void smalltide_nemochonk_stage_rescue(
    uint4* dst, const uint64_t* plan, uint32_t slab_vecs
) {
    uint32_t n = static_cast<uint32_t>(plan[0]);
    for (uint32_t j = 0; j < n; ++j) {
        const uint4* src = reinterpret_cast<const uint4*>(plan[j + 1]);
        for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
             i < slab_vecs; i += blockDim.x * gridDim.x) {
            dst[j * slab_vecs + i] = src[i];
        }
    }
}

// Grid: (1, 1, 1), Block: 256.
extern "C" __global__ void smalltide_nemochonk_doorbell_publish_f32(
    uint8_t* __restrict__ mapped_ring,
    uint32_t* __restrict__ d_mc_vram,
    const uint32_t* __restrict__ route,
    const uint32_t* __restrict__ slot_table,
    const float* __restrict__ z_in,
    uint32_t layer,
    uint32_t rows,
    uint32_t hidden,
    uint64_t step_seq
) {
    if (rows == 0u || rows > 8u || hidden > 2048u) return;
    uint32_t tid = threadIdx.x;
    uint8_t* slot = mapped_ring + 64ull + static_cast<size_t>(layer) * NC_DOORBELL_LAYER_STRIDE;
    uint32_t np = rows * 10u;

    __shared__ uint32_t s_miss_cnt;
    __shared__ uint32_t s_n_act;
    __shared__ uint8_t s_act_rows[8];
    __shared__ uint8_t s_is_miss[80];
    __shared__ uint16_t s_miss_pairs[80];
    __shared__ uint64_t s_seq;

    if (tid < np) {
        uint32_t r = tid / 10u;
        uint32_t k = tid - r * 10u;
        uint32_t e = route[static_cast<size_t>(r) * 20u + k];
        float wt = __uint_as_float(route[static_cast<size_t>(r) * 20u + 10u + k]);
        reinterpret_cast<uint16_t*>(slot + 64u)[tid] = static_cast<uint16_t>(e);
        reinterpret_cast<float*>(slot + 320u)[tid] = wt;
        s_is_miss[tid] = (e < 512u && slot_table[e] == 0xFFFFFFFFu) ? 1u : 0u;
    } else if (tid == 128u) {
        s_seq = (step_seq != 0ull)
            ? step_seq
            : nc_ld_acquire_sys_u64(reinterpret_cast<const uint64_t*>(mapped_ring));
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t mc = 0u;
        uint32_t rmask = 0u;
        for (uint32_t idx = 0u; idx < np; ++idx) {
            if (s_is_miss[idx]) {
                s_miss_pairs[mc++] = static_cast<uint16_t>(idx);
                rmask |= (1u << (idx / 10u));
            }
        }
        uint32_t n_act = 0u;
        for (uint32_t r = 0u; r < rows; ++r) {
            if (rmask & (1u << r)) s_act_rows[n_act++] = static_cast<uint8_t>(r);
        }
        *reinterpret_cast<uint32_t*>(slot + 16u) = mc;
        *reinterpret_cast<uint32_t*>(slot + 20u) = rows;
        if (d_mc_vram != nullptr) d_mc_vram[layer] = mc;
        s_miss_cnt = mc;
        s_n_act = n_act;
    }
    __syncthreads();

    uint32_t mc = s_miss_cnt;
    if (mc > 0u) {
        if (tid < mc) {
            reinterpret_cast<uint16_t*>(slot + 832u)[tid] = s_miss_pairs[tid];
        }
        uint32_t n_act = s_n_act;
        uint32_t n_blk_row = hidden >> 4;
        uint32_t total_blks = n_act * n_blk_row;
        int8_t* q8_dst = reinterpret_cast<int8_t*>(slot + 1088u);
        float* sc_dst = reinterpret_cast<float*>(slot + 17472u);
        for (uint32_t idx = tid; idx < total_blks; idx += blockDim.x) {
            uint32_t ar = idx / n_blk_row;
            uint32_t lb = idx - ar * n_blk_row;
            uint32_t r = static_cast<uint32_t>(s_act_rows[ar]);
            uint32_t b = r * n_blk_row + lb;
            const float4* x4 = reinterpret_cast<const float4*>(z_in + static_cast<size_t>(b) * 16u);
            float4 v0 = x4[0], v1 = x4[1], v2 = x4[2], v3 = x4[3];
            float amax = fmaxf(
                fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))),
                fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w)))
            );
            amax = fmaxf(
                amax,
                fmaxf(
                    fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))),
                    fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w)))
                )
            );
            uint4* dst16 = reinterpret_cast<uint4*>(q8_dst + static_cast<size_t>(b) * 16u);
            if (amax > 0.0f) {
                float inv = 127.0f / amax;
                sc_dst[b] = 0.5f * (amax / 127.0f);
                auto pack4 = [&](float a, float bb, float c, float d) -> uint32_t {
                    int i0 = max(-127, min(127, __float2int_rn(a * inv)));
                    int i1 = max(-127, min(127, __float2int_rn(bb * inv)));
                    int i2 = max(-127, min(127, __float2int_rn(c * inv)));
                    int i3 = max(-127, min(127, __float2int_rn(d * inv)));
                    return (static_cast<uint32_t>(i0 & 0xFF))
                        | (static_cast<uint32_t>(i1 & 0xFF) << 8)
                        | (static_cast<uint32_t>(i2 & 0xFF) << 16)
                        | (static_cast<uint32_t>(i3 & 0xFF) << 24);
                };
                *dst16 = make_uint4(
                    pack4(v0.x, v0.y, v0.z, v0.w),
                    pack4(v1.x, v1.y, v1.z, v1.w),
                    pack4(v2.x, v2.y, v2.z, v2.w),
                    pack4(v3.x, v3.y, v3.z, v3.w)
                );
            } else {
                sc_dst[b] = 0.0f;
                *dst16 = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        nc_st_release_sys_u64(reinterpret_cast<uint64_t*>(slot + 0u), s_seq);
    }
}

// Grid: (1, 1, 1), Block: 256.
extern "C" __global__ void smalltide_nemochonk_doorbell_wait_scatter_f32(
    float* __restrict__ moe_tmp,
    const uint8_t* __restrict__ mapped_ring,
    const uint32_t* __restrict__ d_mc_vram,
    uint32_t layer,
    uint32_t hidden,
    uint64_t step_seq
) {
    if (d_mc_vram != nullptr && d_mc_vram[layer] == 0u) return;
    uint32_t tid = threadIdx.x;
    const uint8_t* slot = mapped_ring + 64ull + static_cast<size_t>(layer) * NC_DOORBELL_LAYER_STRIDE;

    __shared__ uint32_t s_mc;
    __shared__ uint16_t s_pairs[80];
    if (tid == 0u) {
        uint32_t mc = (d_mc_vram != nullptr)
            ? d_mc_vram[layer]
            : *reinterpret_cast<const volatile uint32_t*>(slot + 16u);
        s_mc = mc;
        if (mc > 0u) {
            uint64_t seq = (step_seq != 0ull)
                ? step_seq
                : nc_ld_acquire_sys_u64(reinterpret_cast<const uint64_t*>(mapped_ring));
            const uint64_t* done_ptr = reinterpret_cast<const uint64_t*>(slot + 8u);
            const uint32_t* abort_ptr = reinterpret_cast<const uint32_t*>(slot + 24u);
            uint32_t spins = 0u;
            while (nc_ld_acquire_sys_u64(done_ptr) < seq) {
                st_spin_sleep();
                if ((++spins & 63u) == 0u) {
                    if (*reinterpret_cast<const volatile uint32_t*>(abort_ptr) != 0u || spins > 20000000u) {
                        s_mc = 0u;
                        break;
                    }
                }
            }
        }
    }
    __syncthreads();

    uint32_t mc = s_mc;
    if (mc == 0u) return;
    if (tid < mc) {
        s_pairs[tid] = *reinterpret_cast<const volatile uint16_t*>(slot + 832u + tid * 2u);
    }
    __syncthreads();

    uint32_t h4 = hidden >> 2;
    const float4* src_base = reinterpret_cast<const float4*>(slot + 21568u);
    float4* dst_base = reinterpret_cast<float4*>(moe_tmp);
    for (uint32_t m = 0u; m < mc; ++m) {
        uint32_t dst_slot = static_cast<uint32_t>(s_pairs[m]);
        const float4* src = src_base + static_cast<size_t>(m) * h4;
        float4* dst = dst_base + static_cast<size_t>(dst_slot) * h4;
        for (uint32_t i = tid; i < h4; i += blockDim.x) {
            dst[i] = __ldcv(src + i);
        }
    }
}

// Resolve expert slab pointer: VRAM pool when `slot != 0xFFFFFFFFu`, otherwise direct zero-copy
// GPU-mapped Pinned Host RAM pointer (`cuMemHostGetDevicePointer`) indexed by `exp_id` (`work[3]`).
__device__ __forceinline__ const uint8_t* nc_resolve_slab(
    const uint8_t* __restrict__ pool,
    const uint64_t* __restrict__ host_slabs,
    uint64_t slab_stride,
    uint32_t slot,
    uint32_t exp_id
) {
    if (slot != 0xFFFFFFFFu) {
        return pool + static_cast<size_t>(slot) * slab_stride;
    }
    return reinterpret_cast<const uint8_t*>(__ldg(host_slabs + exp_id));
}

// 512-expert GPU grouper + z_in (f32 -> f16 in xscratch) in ONE launch for all `rows >= 1`.
// Grid: (1 + extra_f16_blocks, 1, 1), Block: 512.
extern "C" __global__ void smalltide_nemochonk_moe_group_512(
    uint32_t* __restrict__ desc,
    const uint32_t* __restrict__ route,
    const uint32_t* __restrict__ slot_table,
    __half* __restrict__ x16,
    const float* __restrict__ z_in,
    uint32_t rows,
    uint32_t hidden,
    uint32_t top_k,
    uint32_t pairs_off_u32,
    uint32_t max_work,
    uint32_t n_launch_work,
    const uint64_t* __restrict__ host_slabs,
    uint32_t* __restrict__ layer_hit_counts
) {
    uint32_t tid = threadIdx.x;

    // Parallel z_in -> x16 across extra blocks when gridDim.x > 1, or inside block 0 when gridDim.x == 1.
    if (gridDim.x > 1u) {
        if (blockIdx.x > 0u) {
            uint32_t n4 = (rows * hidden) >> 2;
            uint32_t i = (blockIdx.x - 1u) * 512u + tid;
            const float4* x4 = reinterpret_cast<const float4*>(z_in);
            uint2* dst2 = reinterpret_cast<uint2*>(x16);
            for (; i < n4; i += (gridDim.x - 1u) * 512u) {
                float4 fv = __ldg(x4 + i);
                __half2 h0 = __float22half2_rn(make_float2(fv.x, fv.y));
                __half2 h1 = __float22half2_rn(make_float2(fv.z, fv.w));
                dst2[i] = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
            }
            return;
        }
    } else {
        uint32_t n4 = (rows * hidden) >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(z_in);
        uint2* dst2 = reinterpret_cast<uint2*>(x16);
        for (uint32_t i = tid; i < n4; i += 512u) {
            float4 fv = __ldg(x4 + i);
            __half2 h0 = __float22half2_rn(make_float2(fv.x, fv.y));
            __half2 h1 = __float22half2_rn(make_float2(fv.z, fv.w));
            dst2[i] = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
        }
    }

    __shared__ uint32_t s_cnt[512];
    __shared__ uint32_t s_cur[512];
    __shared__ uint32_t s_slot[512];
    __shared__ uint32_t s_wsum[16];
    __shared__ uint32_t s_osum[16];
    __shared__ uint32_t s_tot_nw;

    s_cnt[tid] = 0u;
    __syncthreads();

    uint32_t stride_words = 2u * top_k;
    uint32_t total_pairs = rows * top_k;
    for (uint32_t q = tid; q < total_pairs; q += 512u) {
        uint32_t r = q / top_k;
        uint32_t k = q - r * top_k;
        uint32_t e = route[static_cast<size_t>(r) * stride_words + k];
        if (e < 512u) atomicAdd(&s_cnt[e], 1u);
    }
    __syncthreads();

    uint32_t raw_cnt = s_cnt[tid];
    if (layer_hit_counts != nullptr && raw_cnt > 0u) {
        layer_hit_counts[tid] += raw_cnt;
    }
    uint32_t slot = slot_table[tid];
    bool has_host = (slot == 0xFFFFFFFFu && host_slabs != nullptr && __ldg(host_slabs + tid) != 0ull);
    uint32_t elig_slot = (slot != 0xFFFFFFFFu) ? slot : (has_host ? 0xFFFFFFFFu : 0xFFFFFFFEu);
    s_slot[tid] = elig_slot;
    uint32_t c = (elig_slot != 0xFFFFFFFEu) ? raw_cnt : 0u;
    uint32_t nw = (c + 15u) >> 4;

    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t w_inc = nw, o_inc = c;
    #pragma unroll
    for (uint32_t d = 1u; d < 32u; d <<= 1u) {
        uint32_t wu = __shfl_up_sync(0xFFFFFFFFu, w_inc, d);
        uint32_t ou = __shfl_up_sync(0xFFFFFFFFu, o_inc, d);
        if (lane >= d) {
            w_inc += wu;
            o_inc += ou;
        }
    }
    if (lane == 31u) {
        s_wsum[wid] = w_inc;
        s_osum[wid] = o_inc;
    }
    uint32_t wi0 = w_inc - nw;
    uint32_t off = o_inc - c;
    __syncthreads();

    if (wid == 0u) {
        uint32_t wn = (lane < 16u) ? s_wsum[lane] : 0u;
        uint32_t on = (lane < 16u) ? s_osum[lane] : 0u;
        uint32_t w_sc = wn, o_sc = on;
        #pragma unroll
        for (uint32_t d = 1u; d < 16u; d <<= 1u) {
            uint32_t wu = __shfl_up_sync(0xFFFFFFFFu, w_sc, d);
            uint32_t ou = __shfl_up_sync(0xFFFFFFFFu, o_sc, d);
            if (lane >= d) {
                w_sc += wu;
                o_sc += ou;
            }
        }
        if (lane < 16u) {
            s_wsum[lane] = w_sc - wn;
            s_osum[lane] = o_sc - on;
        }
        if (lane == 15u) s_tot_nw = w_sc;
    }
    __syncthreads();

    wi0 += s_wsum[wid];
    off += s_osum[wid];
    s_cur[tid] = off;

    uint32_t* work = desc;
    uint32_t* pairs = desc + pairs_off_u32;

    if (nw > 0u) {
        uint32_t wi = wi0;
        for (uint32_t p = 0u; p < c; p += 16u, ++wi) {
            if (wi < max_work) {
                work[wi * 4u + 0u] = slot;
                work[wi * 4u + 1u] = off + p;
                work[wi * 4u + 2u] = min(16u, c - p);
                work[wi * 4u + 3u] = tid;
            }
        }
    }
    uint32_t zero_lim = min(n_launch_work, max_work);
    for (uint32_t k = s_tot_nw + tid; k < zero_lim; k += 512u) {
        work[k * 4u + 0u] = 0u;
        work[k * 4u + 1u] = 0u;
        work[k * 4u + 2u] = 0u;
        work[k * 4u + 3u] = 0u;
    }
    __syncthreads();

    for (uint32_t q = tid; q < total_pairs; q += 512u) {
        uint32_t r = q / top_k;
        uint32_t k = q - r * top_k;
        uint32_t e = route[static_cast<size_t>(r) * stride_words + k];
        if (e < 512u && s_slot[e] != 0xFFFFFFFEu) {
            uint32_t pos = atomicAdd(&s_cur[e], 1u);
            pairs[pos] = q;
        }
    }
}

// Fused `router_topk10` + `z_in -> x16` cast + `moe_group_512` in ONE 512-thread CTA (`rows <= 16`, `num_experts == 512`).
// Eliminates 1 launch & global round-trip of `route` per MoE layer on decode/verify (`rows = 1..16`).
// Grid: (1, 1, 1), Block: 512 (16 warps, warp `r` handles row `r`'s top-10 selection).
extern "C" __global__ void smalltide_nemochonk_router_topk10_group_512_f32(
    uint32_t* __restrict__ desc,
    uint32_t* __restrict__ route,
    __half* __restrict__ x16,
    const float* __restrict__ logits,
    const float* __restrict__ router_biases,
    const uint32_t* __restrict__ slot_table,
    const float* __restrict__ z_in,
    float routed_scale,
    uint32_t bias_in_logit_space,
    uint32_t rows,
    uint32_t hidden,
    uint32_t pairs_off_u32,
    uint32_t max_work,
    uint32_t n_launch_work,
    const uint64_t* __restrict__ host_slabs,
    uint32_t* __restrict__ layer_hit_counts
) {
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;

    __shared__ uint32_t s_cnt[512];
    __shared__ uint32_t s_cur[512];
    __shared__ uint32_t s_slot[512];
    __shared__ uint32_t s_row_exp[16][10];
    __shared__ uint32_t s_wsum[16];
    __shared__ uint32_t s_osum[16];
    __shared__ uint32_t s_tot_nw;

    s_cnt[tid] = 0u;
    __syncthreads();
    st_pdl_wait();
    // Cast `z_in [rows, hidden]` -> `x16` using all 512 threads; warps `wid < rows` proceed
    // straight into top-10 without waiting for warps `rows..15` (synced before prefix scan below).
    {
        uint32_t n4 = (rows * hidden) >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(z_in);
        uint2* dst2 = reinterpret_cast<uint2*>(x16);
        for (uint32_t i = tid; i < n4; i += 512u) {
            float4 fv = __ldg(x4 + i);
            __half2 h0 = __float22half2_rn(make_float2(fv.x, fv.y));
            __half2 h1 = __float22half2_rn(make_float2(fv.z, fv.w));
            dst2[i] = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
        }
    }

    // Warp `wid` computes exact top-10 for row `wid` (`wid < rows <= 16`).
    // Uses a 16-bit register bitmask `alive` (ZERO runtime array indexing -> ZERO local-memory spills!)
    // and defers `expf` to only the 10 winners when `bias_in_logit_space != 0`.
    if (wid < rows) {
        float my_s[16];
        float my_sel[16];
        const float* lr = logits + static_cast<size_t>(wid) * 512u;
        const bool logit_bias = (bias_in_logit_space != 0u);
        #pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            uint32_t e = lane + j * 32u;
            float lv = __ldg(lr + e);
            float bv = __ldg(router_biases + e);
            if (logit_bias) {
                my_s[j] = lv;
                my_sel[j] = lv + bv;
            } else {
                float sv = 1.0f / (1.0f + expf(-lv));
                my_s[j] = sv;
                my_sel[j] = sv + bv;
            }
        }

        uint32_t alive = 0xFFFFu;
        uint32_t picked_id = 0u;
        float picked_s = 0.0f;
        float sum_s = 0.0f;

        #pragma unroll
        for (uint32_t k = 0u; k < 10u; ++k) {
            float best_c = -3.4028234e38f;
            uint32_t best_e = 0xFFFFFFFFu;
            float best_s = 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) {
                if (alive & (1u << j)) {
                    float c = my_sel[j];
                    if (c > best_c) {
                        best_c = c;
                        best_e = lane + j * 32u;
                        best_s = my_s[j];
                    }
                }
            }
            #pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                float oc = __shfl_xor_sync(0xFFFFFFFFu, best_c, off);
                uint32_t oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
                float os = __shfl_xor_sync(0xFFFFFFFFu, best_s, off);
                if (oc > best_c || (oc == best_c && oe < best_e)) {
                    best_c = oc;
                    best_e = oe;
                    best_s = os;
                }
            }
            if ((best_e & 31u) == lane) {
                alive &= ~(1u << (best_e >> 5));
            }
            float win_s = logit_bias ? (1.0f / (1.0f + expf(-best_s))) : best_s;
            if (lane == k) {
                picked_id = best_e;
                picked_s = win_s;
            }
            sum_s += win_s;
        }

        if (lane < 10u) {
            float scale = routed_scale / fmaxf(sum_s, 1e-20f);
            uint32_t* dst = route + static_cast<size_t>(wid) * 20u;
            dst[lane] = picked_id;
            reinterpret_cast<float*>(dst + 10u)[lane] = picked_s * scale;
            s_row_exp[wid][lane] = picked_id;
            if (picked_id < 512u) atomicAdd(&s_cnt[picked_id], 1u);
        }
    }
    __syncthreads();

    uint32_t raw_cnt = s_cnt[tid];
    if (layer_hit_counts != nullptr && raw_cnt > 0u) {
        layer_hit_counts[tid] += raw_cnt;
    }
    uint32_t slot = slot_table[tid];
    bool has_host = (slot == 0xFFFFFFFFu && host_slabs != nullptr && __ldg(host_slabs + tid) != 0ull);
    uint32_t elig_slot = (slot != 0xFFFFFFFFu) ? slot : (has_host ? 0xFFFFFFFFu : 0xFFFFFFFEu);
    s_slot[tid] = elig_slot;
    uint32_t c = (elig_slot != 0xFFFFFFFEu) ? raw_cnt : 0u;
    uint32_t nw = (c + 15u) >> 4;

    uint32_t w_inc = nw, o_inc = c;
    #pragma unroll
    for (uint32_t d = 1u; d < 32u; d <<= 1u) {
        uint32_t wu = __shfl_up_sync(0xFFFFFFFFu, w_inc, d);
        uint32_t ou = __shfl_up_sync(0xFFFFFFFFu, o_inc, d);
        if (lane >= d) {
            w_inc += wu;
            o_inc += ou;
        }
    }
    if (lane == 31u) {
        s_wsum[wid] = w_inc;
        s_osum[wid] = o_inc;
    }
    uint32_t wi0 = w_inc - nw;
    uint32_t off = o_inc - c;
    __syncthreads();

    if (wid == 0u) {
        uint32_t wn = (lane < 16u) ? s_wsum[lane] : 0u;
        uint32_t on = (lane < 16u) ? s_osum[lane] : 0u;
        uint32_t w_sc = wn, o_sc = on;
        #pragma unroll
        for (uint32_t d = 1u; d < 16u; d <<= 1u) {
            uint32_t wu = __shfl_up_sync(0xFFFFFFFFu, w_sc, d);
            uint32_t ou = __shfl_up_sync(0xFFFFFFFFu, o_sc, d);
            if (lane >= d) {
                w_sc += wu;
                o_sc += ou;
            }
        }
        if (lane < 16u) {
            s_wsum[lane] = w_sc - wn;
            s_osum[lane] = o_sc - on;
        }
        if (lane == 15u) s_tot_nw = w_sc;
    }
    __syncthreads();

    wi0 += s_wsum[wid];
    off += s_osum[wid];
    s_cur[tid] = off;

    uint32_t* work = desc;
    uint32_t* pairs = desc + pairs_off_u32;

    if (nw > 0u) {
        uint32_t wi = wi0;
        for (uint32_t p = 0u; p < c; p += 16u, ++wi) {
            if (wi < max_work) {
                work[wi * 4u + 0u] = slot;
                work[wi * 4u + 1u] = off + p;
                work[wi * 4u + 2u] = min(16u, c - p);
                work[wi * 4u + 3u] = tid;
            }
        }
    }
    uint32_t zero_lim = min(n_launch_work, max_work);
    for (uint32_t k = s_tot_nw + tid; k < zero_lim; k += 512u) {
        work[k * 4u + 0u] = 0u;
        work[k * 4u + 1u] = 0u;
        work[k * 4u + 2u] = 0u;
        work[k * 4u + 3u] = 0u;
    }
    __syncthreads();

    uint32_t total_pairs = rows * 10u;
    if (tid < total_pairs) {
        uint32_t r = tid / 10u;
        uint32_t k = tid - r * 10u;
        uint32_t e = s_row_exp[r][k];
        if (e < 512u && s_slot[e] != 0xFFFFFFFEu) {
            uint32_t pos = atomicAdd(&s_cur[e], 1u);
            pairs[pos] = tid;
        }
    }
}

// Exact 4x4 in-register transpose across 4 consecutive lanes (`t4 = lane & 3u`) in 4 shuffles total:
// Input: lane `t` holds `(a0, a1, a2, a3)` of item `t`.
// Output: lane `t` holds `(o0, o1, o2, o3)` where `o_k = a_t` of lane `k` (`k = 0..3`).
__device__ __forceinline__ void nc_transpose_4x4_u32(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t t4,
    uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3
) {
    uint32_t p0 = __shfl_xor_sync(0xFFFFFFFFu, (t4 & 1u) ? a0 : a1, 1);
    uint32_t p1 = __shfl_xor_sync(0xFFFFFFFFu, (t4 & 1u) ? a2 : a3, 1);
    uint32_t c0 = (t4 & 1u) ? p0 : a0;
    uint32_t c1 = (t4 & 1u) ? a1 : p0;
    uint32_t c2 = (t4 & 1u) ? p1 : a2;
    uint32_t c3 = (t4 & 1u) ? a3 : p1;
    uint32_t q0 = __shfl_xor_sync(0xFFFFFFFFu, (t4 & 2u) ? c0 : c2, 2);
    uint32_t q1 = __shfl_xor_sync(0xFFFFFFFFu, (t4 & 2u) ? c1 : c3, 2);
    o0 = (t4 & 2u) ? q0 : c0;
    o1 = (t4 & 2u) ? q1 : c1;
    o2 = (t4 & 2u) ? c2 : q0;
    o3 = (t4 & 2u) ? c3 : q1;
}

// Shared MXFP4 matmul engine (`np == 1` fast warp-dot AND `np >= 2` MMA `D = W @ X^T`).
// Note: for `np >= 2`, keeping W in raw unscaled E2M1 inside `m16n8k16` and applying each
// 32-element UE8M0 scale in FP32 prevents FP16 subnormal underflow down to exponent e=1!
template <bool IS_W1, bool SplitW2 = false>
__device__ __forceinline__ void nc_moe_mxfp4_body(
    void* __restrict__ out_ptr,
    const __half* __restrict__ x16,
    const uint8_t* __restrict__ pool,
    const uint32_t* __restrict__ work,
    const uint32_t* __restrict__ pairs,
    uint64_t slab_stride,
    uint32_t K,
    uint32_t N,
    uint32_t top_k,
    uint32_t pair_sub = 0u,
    uint32_t n_tile_override = 0xFFFFFFFFu,
    uint16_t* __restrict__ nz_bm16 = nullptr,
    float sparse_eps = 0.0f,
    const uint64_t* __restrict__ host_slabs = nullptr
) {
    uint32_t wi = SplitW2 ? blockIdx.x / 4u : blockIdx.x;
    uint32_t sub_half = SplitW2 ? (blockIdx.x & 3u) : pair_sub;
    uint32_t slot = work[wi * 4u + 0u];
    uint32_t p0_all = work[wi * 4u + 1u];
    uint32_t np_all = work[wi * 4u + 2u];
    uint32_t exp_id = work[wi * 4u + 3u];
    if (sub_half * 16u >= np_all) return;
    if (SplitW2 && sub_half >= 2u) return;
    uint32_t p0 = p0_all + sub_half * 16u;
    uint32_t np = (SplitW2 || pair_sub > 0u || np_all > 16u) ? min(16u, np_all - sub_half * 16u) : np_all;
    if (np == 0u) return;

    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;

    __shared__ uint32_t s_pairs[16];
    __shared__ uint4 s_x16[96]; // 1.5 KiB: caches `x16` (`K == 768`) once for all 4 warps on `np == 1`!
    if (tid < np && tid < 16u) s_pairs[tid] = pairs[p0 + tid];
    __syncthreads();

    uint32_t n_base = (n_tile_override != 0xFFFFFFFFu) ? n_tile_override : (blockIdx.y * 64u);
    uint32_t n0 = n_base + wid * 16u;

    const uint8_t* slab = nc_resolve_slab(pool, host_slabs, slab_stride, slot, exp_id);
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint8_t* w_base = slab + (IS_W1 ? hdr->w13_weight_offset : hdr->w2_weight_offset);
    const uint8_t* s_base = slab + (IS_W1 ? hdr->w13_scale_offset : hdr->w2_scale_offset);
    size_t wrow = K >> 1;
    size_t srow = K >> 5;

    if (np == 1u) {
        // 8 lanes/row x uint4 (16B) = 128B full GDDR7 cache-line bursts per row (`4` rows/warp x 4 passes
        // = 16 rows/warp). For `K == 768` (`n_blk == 24`), stage `x16` ONCE in SMEM (`1.5 KiB`) and
        // pipeline `rg = 0..3` 1-ahead with plain `__ldg` (ZERO `asm volatile`, ZERO serial GDDR7 stalls!).
        uint32_t q0 = s_pairs[0];
        uint32_t x_row = IS_W1 ? (q0 / top_k) : q0;
        const uint4* xv_g = reinterpret_cast<const uint4*>(x16 + static_cast<size_t>(x_row) * K);
        uint32_t n_blk = K >> 5;
        bool use_smem_x = (n_blk == 24u);
        if (use_smem_x) {
            if (tid < 96u) s_x16[tid] = __ldg(xv_g + tid);
            __syncthreads();
        }
        if (wid >= 4u || n0 >= N) return;
        const uint4* xv = use_smem_x ? s_x16 : xv_g;

        uint32_t row_grp = lane >> 3;
        uint32_t sub = lane & 7u;
        uint16_t m16_acc = 0u;

        auto accum_blk = [&](uint4 w16, float bs, uint32_t b, float& acc) {
            uint32_t xoff = b << 2;
            uint4 xa = use_smem_x ? xv[xoff + 0u] : __ldg(xv + xoff + 0u);
            uint4 xb = use_smem_x ? xv[xoff + 1u] : __ldg(xv + xoff + 1u);
            uint4 xc = use_smem_x ? xv[xoff + 2u] : __ldg(xv + xoff + 2u);
            uint4 xd = use_smem_x ? xv[xoff + 3u] : __ldg(xv + xoff + 3u);

            float dot = 0.0f;
            auto dot8 = [&](uint32_t ww, uint4 xw) {
                float4 ev, od;
                e2m1x8(ww, ev, od);
                float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&xw.x));
                float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&xw.y));
                float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&xw.z));
                float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&xw.w));
                dot = fmaf(ev.x, f0.x, fmaf(od.x, f0.y, dot));
                dot = fmaf(ev.y, f1.x, fmaf(od.y, f1.y, dot));
                dot = fmaf(ev.z, f2.x, fmaf(od.z, f2.y, dot));
                dot = fmaf(ev.w, f3.x, fmaf(od.w, f3.y, dot));
            };
            dot8(w16.x, xa);
            dot8(w16.y, xb);
            dot8(w16.z, xc);
            dot8(w16.w, xd);
            acc = fmaf(dot, bs, acc);
        };

        if (n_blk == 24u) {
            const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
            uint32_t row0 = n0 + row_grp;
            bool ok_cur = (row0 < N);
            const uint4* wv0 = reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(ok_cur ? row0 : 0u) * wrow);
            const uint8_t* sv0 = s_base + static_cast<size_t>(ok_cur ? row0 : 0u) * srow;
            uint4 w0 = ok_cur ? __ldg(wv0 + sub) : zero4;
            uint4 w1 = ok_cur ? __ldg(wv0 + sub + 8u) : zero4;
            uint4 w2 = ok_cur ? __ldg(wv0 + sub + 16u) : zero4;
            uint8_t s0_u = ok_cur ? __ldg(sv0 + sub) : 0u;
            uint8_t s1_u = ok_cur ? __ldg(sv0 + sub + 8u) : 0u;
            uint8_t s2_u = ok_cur ? __ldg(sv0 + sub + 16u) : 0u;

            #pragma unroll
            for (uint32_t rg = 0u; rg < 4u; ++rg) {
                uint32_t out_row = n0 + rg * 4u + row_grp;
                uint4 nw0 = zero4, nw1 = zero4, nw2 = zero4;
                uint8_t ns0_u = 0u, ns1_u = 0u, ns2_u = 0u;
                if (rg + 1u < 4u) {
                    uint32_t nxt_row = out_row + 4u;
                    bool ok_nxt = (nxt_row < N);
                    const uint4* wvn = reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(ok_nxt ? nxt_row : 0u) * wrow);
                    const uint8_t* svn = s_base + static_cast<size_t>(ok_nxt ? nxt_row : 0u) * srow;
                    nw0 = ok_nxt ? __ldg(wvn + sub) : zero4;
                    nw1 = ok_nxt ? __ldg(wvn + sub + 8u) : zero4;
                    nw2 = ok_nxt ? __ldg(wvn + sub + 16u) : zero4;
                    ns0_u = ok_nxt ? __ldg(svn + sub) : 0u;
                    ns1_u = ok_nxt ? __ldg(svn + sub + 8u) : 0u;
                    ns2_u = ok_nxt ? __ldg(svn + sub + 16u) : 0u;
                }

                float acc = 0.0f;
                if (out_row < N) {
                    accum_blk(w0, decode_ue8m0(s0_u), sub, acc);
                    accum_blk(w1, decode_ue8m0(s1_u), sub + 8u, acc);
                    accum_blk(w2, decode_ue8m0(s2_u), sub + 16u, acc);
                }
                acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
                acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
                acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
                float out_v = 0.0f;
                if (sub == 0u && out_row < N) {
                    if constexpr (IS_W1) {
                        out_v = nc_clamped_relu2(acc, 16.0f);
                        if (out_v <= sparse_eps) out_v = 0.0f;
                        __half* dst = reinterpret_cast<__half*>(out_ptr);
                        dst[static_cast<size_t>(q0) * N + out_row] = __float2half_rn(out_v);
                    } else {
                        float* dst = reinterpret_cast<float*>(out_ptr);
                        dst[static_cast<size_t>(q0) * N + out_row] = acc;
                    }
                }
                if constexpr (IS_W1) {
                    if (nz_bm16 != nullptr && np_all <= 4u && N == 4096u) {
                        uint32_t b4 = __ballot_sync(0xFFFFFFFFu, sub == 0u && out_row < N && out_v > sparse_eps);
                        uint32_t m4 = ((b4 >> 0u) & 1u)
                                    | (((b4 >> 8u) & 1u) << 1)
                                    | (((b4 >> 16u) & 1u) << 2)
                                    | (((b4 >> 24u) & 1u) << 3);
                        m16_acc |= static_cast<uint16_t>(m4 << (rg * 4u));
                    }
                }
                w0 = nw0; w1 = nw1; w2 = nw2;
                s0_u = ns0_u; s1_u = ns1_u; s2_u = ns2_u;
            }
        } else {
            #pragma unroll 1
            for (uint32_t rg = 0u; rg < 4u; ++rg) {
                uint32_t out_row = n0 + rg * 4u + row_grp;
                float acc = 0.0f;
                if (out_row < N) {
                    const uint4* wv = reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(out_row) * wrow);
                    const uint8_t* sv = s_base + static_cast<size_t>(out_row) * srow;
                    for (uint32_t b = sub; b < n_blk; b += 8u) {
                        uint4 w16 = __ldg(wv + b);
                        float bs = decode_ue8m0(__ldg(sv + b));
                        accum_blk(w16, bs, b, acc);
                    }
                }
                acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
                acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
                acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
                float out_v = 0.0f;
                if (sub == 0u && out_row < N) {
                    if constexpr (IS_W1) {
                        out_v = nc_clamped_relu2(acc, 16.0f);
                        if (out_v <= sparse_eps) out_v = 0.0f;
                        __half* dst = reinterpret_cast<__half*>(out_ptr);
                        dst[static_cast<size_t>(q0) * N + out_row] = __float2half_rn(out_v);
                    } else {
                        float* dst = reinterpret_cast<float*>(out_ptr);
                        dst[static_cast<size_t>(q0) * N + out_row] = acc;
                    }
                }
                if constexpr (IS_W1) {
                    if (nz_bm16 != nullptr && np_all <= 4u && N == 4096u) {
                        uint32_t b4 = __ballot_sync(0xFFFFFFFFu, sub == 0u && out_row < N && out_v > sparse_eps);
                        uint32_t m4 = ((b4 >> 0u) & 1u)
                                    | (((b4 >> 8u) & 1u) << 1)
                                    | (((b4 >> 16u) & 1u) << 2)
                                    | (((b4 >> 24u) & 1u) << 3);
                        m16_acc |= static_cast<uint16_t>(m4 << (rg * 4u));
                    }
                }
            }
        }
        if constexpr (IS_W1) {
            if (nz_bm16 != nullptr && np_all <= 4u && N == 4096u && lane == 0u) {
                nz_bm16[static_cast<size_t>(wi) * 256u + blockIdx.y * 4u + wid] = m16_acc;
            }
        }
        return;
    }

    if (wid >= 4u || n0 >= N) return;

    // np >= 2: Tensor Core path D = W @ X^T
    uint32_t g = lane >> 2;
    uint32_t t4 = lane & 3u;
    uint32_t nl = n0 + g;
    uint32_t nh = nl + 8u;
    bool blo = nl < N;
    bool bhi = nh < N;
    const uint8_t* w_lo = w_base + static_cast<size_t>(blo ? nl : 0u) * wrow;
    const uint8_t* w_hi = w_base + static_cast<size_t>(bhi ? nh : 0u) * wrow;
    const uint8_t* s_lo = s_base + static_cast<size_t>(blo ? nl : 0u) * srow;
    const uint8_t* s_hi = s_base + static_cast<size_t>(bhi ? nh : 0u) * srow;

    bool skip_hi = (np <= 8u);
    uint32_t m_lo = g;
    uint32_t m_hi = g + 8u;
    bool ok0 = m_lo < np;
    bool ok1 = !skip_hi && (m_hi < np);
    uint32_t xrow0 = ok0 ? (IS_W1 ? (s_pairs[m_lo] / top_k) : s_pairs[m_lo]) : 0u;
    uint32_t xrow1 = ok1 ? (IS_W1 ? (s_pairs[m_hi] / top_k) : s_pairs[m_hi]) : 0u;
    const __half* ar0 = x16 + static_cast<size_t>(xrow0) * K;
    const __half* ar1 = x16 + static_cast<size_t>(xrow1) * K;

    MmaTile16x16 c = mma_zero();
    uint32_t n_blk = K >> 5;
    auto run_mma_blk = [&](uint32_t wl, uint32_t wh, float sl, float sh, uint32_t b_idx) {
        uint32_t al[4], ah[4];
        nc_e2m1x8_to_f16x2_unscaled(wl, al[0], al[1], al[2], al[3]);
        nc_e2m1x8_to_f16x2_unscaled(wh, ah[0], ah[1], ah[2], ah[3]);

        uint32_t xoff = (b_idx << 5) + t4 * 8u;
        uint4 b0 = ok0 ? __ldg(reinterpret_cast<const uint4*>(ar0 + xoff)) : make_uint4(0u, 0u, 0u, 0u);
        uint4 b1 = ok1 ? __ldg(reinterpret_cast<const uint4*>(ar1 + xoff)) : make_uint4(0u, 0u, 0u, 0u);

        MmaTile16x16 t = mma_zero();
        if (skip_hi) {
            st_mma_m16n8k16_f16(t.v[0], t.v[1], t.v[2], t.v[3], al[0], ah[0], al[1], ah[1], b0.x, b0.y, 0.0f, 0.0f, 0.0f, 0.0f);
            st_mma_m16n8k16_f16(t.v[0], t.v[1], t.v[2], t.v[3], al[2], ah[2], al[3], ah[3], b0.z, b0.w, t.v[0], t.v[1], t.v[2], t.v[3]);
            c.v[0] = fmaf(t.v[0], sl, c.v[0]);
            c.v[1] = fmaf(t.v[1], sl, c.v[1]);
            c.v[2] = fmaf(t.v[2], sh, c.v[2]);
            c.v[3] = fmaf(t.v[3], sh, c.v[3]);
        } else {
            st_mma_16x16x16_f16(t, al[0], ah[0], al[1], ah[1], b0.x, b0.y, b1.x, b1.y);
            st_mma_16x16x16_f16(t, al[2], ah[2], al[3], ah[3], b0.z, b0.w, b1.z, b1.w);
            c.v[0] = fmaf(t.v[0], sl, c.v[0]);
            c.v[1] = fmaf(t.v[1], sl, c.v[1]);
            c.v[4] = fmaf(t.v[4], sl, c.v[4]);
            c.v[5] = fmaf(t.v[5], sl, c.v[5]);
            c.v[2] = fmaf(t.v[2], sh, c.v[2]);
            c.v[3] = fmaf(t.v[3], sh, c.v[3]);
            c.v[6] = fmaf(t.v[6], sh, c.v[6]);
            c.v[7] = fmaf(t.v[7], sh, c.v[7]);
        }
    };
    if ((n_blk & 3u) == 0u && n_blk > 0u) {
        // 1-ahead pipelined 64B full-sector `__ldg(uint4*)` (4 consecutive MXFP4 blocks per row,
        // exact 4-shuffle 4x4 transpose, 1 single u32 load for 4 UE8M0 scales, ZERO `asm volatile`!).
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        uint4 vl = blo ? __ldg(reinterpret_cast<const uint4*>(w_lo + t4 * 16u)) : zero4;
        uint4 vh = bhi ? __ldg(reinterpret_cast<const uint4*>(w_hi + t4 * 16u)) : zero4;
        uint32_t sl4 = blo ? __ldg(reinterpret_cast<const uint32_t*>(s_lo)) : 0u;
        uint32_t sh4 = bhi ? __ldg(reinterpret_cast<const uint32_t*>(s_hi)) : 0u;
        for (uint32_t b = 0u; b < n_blk; b += 4u) {
            uint4 vl_nxt = zero4, vh_nxt = zero4;
            uint32_t sl4_nxt = 0u, sh4_nxt = 0u;
            uint32_t bn = b + 4u;
            if (bn < n_blk) {
                uint32_t woff_n = (bn << 4) + t4 * 16u;
                vl_nxt = blo ? __ldg(reinterpret_cast<const uint4*>(w_lo + woff_n)) : zero4;
                vh_nxt = bhi ? __ldg(reinterpret_cast<const uint4*>(w_hi + woff_n)) : zero4;
                sl4_nxt = blo ? __ldg(reinterpret_cast<const uint32_t*>(s_lo + bn)) : 0u;
                sh4_nxt = bhi ? __ldg(reinterpret_cast<const uint32_t*>(s_hi + bn)) : 0u;
            }

            uint32_t wl0, wl1, wl2, wl3, wh0, wh1, wh2, wh3;
            nc_transpose_4x4_u32(vl.x, vl.y, vl.z, vl.w, t4, wl0, wl1, wl2, wl3);
            nc_transpose_4x4_u32(vh.x, vh.y, vh.z, vh.w, t4, wh0, wh1, wh2, wh3);

            run_mma_blk(wl0, wh0, decode_ue8m0(sl4 & 0xFFu), decode_ue8m0(sh4 & 0xFFu), b + 0u);
            run_mma_blk(wl1, wh1, decode_ue8m0((sl4 >> 8) & 0xFFu), decode_ue8m0((sh4 >> 8) & 0xFFu), b + 1u);
            run_mma_blk(wl2, wh2, decode_ue8m0((sl4 >> 16) & 0xFFu), decode_ue8m0((sh4 >> 16) & 0xFFu), b + 2u);
            run_mma_blk(wl3, wh3, decode_ue8m0(sl4 >> 24), decode_ue8m0(sh4 >> 24), b + 3u);

            vl = vl_nxt; vh = vh_nxt; sl4 = sl4_nxt; sh4 = sh4_nxt;
        }
    } else if (n_blk > 0u) {
        for (uint32_t b = 0u; b < n_blk; ++b) {
            uint32_t woff = (b << 4) + t4 * 4u;
            uint32_t wl = blo ? __ldg(reinterpret_cast<const uint32_t*>(w_lo + woff)) : 0u;
            uint32_t wh = bhi ? __ldg(reinterpret_cast<const uint32_t*>(w_hi + woff)) : 0u;
            float sl = blo ? decode_ue8m0(__ldg(s_lo + b)) : 0.0f;
            float sh = bhi ? decode_ue8m0(__ldg(s_hi + b)) : 0.0f;
            run_mma_blk(wl, wh, sl, sh, b);
        }
    }

    uint32_t m0 = t4 * 2u, m1 = m0 + 1u, m2 = 8u + m0, m3 = m2 + 1u;
    auto write_elem = [&](uint32_t m_idx, uint32_t out_n, float val) -> float {
        size_t dst_idx = static_cast<size_t>(s_pairs[m_idx]) * N + out_n;
        if constexpr (IS_W1) {
            float v = nc_clamped_relu2(val, 16.0f);
            if (v <= sparse_eps) v = 0.0f;
            reinterpret_cast<__half*>(out_ptr)[dst_idx] = __float2half_rn(v);
            return v;
        } else {
            reinterpret_cast<float*>(out_ptr)[dst_idx] = val;
            return val;
        }
    };
    float v_lo0 = 0.0f, v_lo1 = 0.0f, v_hi0 = 0.0f, v_hi1 = 0.0f;
    if (blo) {
        if (m0 < np) v_lo0 = write_elem(m0, nl, c.v[0]);
        if (m1 < np) v_lo1 = write_elem(m1, nl, c.v[1]);
        if (!skip_hi) {
            if (m2 < np) write_elem(m2, nl, c.v[4]);
            if (m3 < np) write_elem(m3, nl, c.v[5]);
        }
    }
    if (bhi) {
        if (m0 < np) v_hi0 = write_elem(m0, nh, c.v[2]);
        if (m1 < np) v_hi1 = write_elem(m1, nh, c.v[3]);
        if (!skip_hi) {
            if (m2 < np) write_elem(m2, nh, c.v[6]);
            if (m3 < np) write_elem(m3, nh, c.v[7]);
        }
    }
    if constexpr (IS_W1) {
        if (nz_bm16 != nullptr && np_all <= 4u && N == 4096u) {
            uint32_t act_lo = (blo && ((m0 < np && v_lo0 > sparse_eps) || (m1 < np && v_lo1 > sparse_eps))) ? 1u : 0u;
            uint32_t act_hi = (bhi && ((m0 < np && v_hi0 > sparse_eps) || (m1 < np && v_hi1 > sparse_eps))) ? 1u : 0u;
            act_lo |= __shfl_xor_sync(0xFFFFFFFFu, act_lo, 1);
            act_hi |= __shfl_xor_sync(0xFFFFFFFFu, act_hi, 1);
            uint32_t b_lo = __ballot_sync(0xFFFFFFFFu, t4 == 0u && act_lo != 0u);
            uint32_t b_hi = __ballot_sync(0xFFFFFFFFu, t4 == 0u && act_hi != 0u);
            if (lane == 0u) {
                uint16_t m16 = 0u;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    m16 |= static_cast<uint16_t>(((b_lo >> (j * 4u)) & 1u) << j);
                    m16 |= static_cast<uint16_t>(((b_hi >> (j * 4u)) & 1u) << (8u + j));
                }
                nz_bm16[static_cast<size_t>(wi) * 256u + blockIdx.y * 4u + wid] = m16;
            }
        }
    }
}

// Grid: (n_launch_work, ceil(inter / 64), 1), Block: 128.
extern "C" __global__ void smalltide_nemochonk_moe_w1_mxfp4_grouped(
    __half* __restrict__ mid16,
    const __half* __restrict__ x16,
    const uint8_t* __restrict__ pool,
    const uint32_t* __restrict__ work,
    const uint32_t* __restrict__ pairs,
    uint64_t slab_stride,
    uint32_t hidden,
    uint32_t inter,
    uint32_t top_k,
    const uint64_t* __restrict__ host_slabs
) {
    st_pdl_wait();
    nc_moe_mxfp4_body<true>(mid16, x16, pool, work, pairs, slab_stride, hidden, inter, top_k, 0u, 0xFFFFFFFFu, nullptr, 0.0f, host_slabs);
}

// Bitmask-emitting W1 (`np_all <= 4`, `inter == 4096`): writes 512B active-neuron bitmask per work item
// so all 12 Y-blocks of W2 skip zero neurons BEFORE scanning `mid16`! Supports 2-tier `sparse_eps`.
extern "C" __global__ void smalltide_nemochonk_moe_w1_mxfp4_grouped_bm(
    __half* __restrict__ mid16,
    const __half* __restrict__ x16,
    const uint8_t* __restrict__ pool,
    const uint32_t* __restrict__ work,
    const uint32_t* __restrict__ pairs,
    uint16_t* __restrict__ nz_bm16,
    uint64_t slab_stride,
    uint32_t hidden,
    uint32_t inter,
    uint32_t top_k,
    float sparse_eps,
    const uint64_t* __restrict__ host_slabs
) {
    st_pdl_wait();
    nc_moe_mxfp4_body<true>(mid16, x16, pool, work, pairs, slab_stride, hidden, inter, top_k, 0u, 0xFFFFFFFFu, nz_bm16, sparse_eps, host_slabs);
}

// 32-pair prefill grouper (`rows >= 128`): groups up to 32 pairs per expert work item so W1 loads
// and decodes each MXFP4 expert weight ONCE across 32 pairs instead of twice across 2x16 pairs!
// Templated 512-expert prefill MoE grouper (`MAX_P` = 32 or 64 pairs per work item).
template <uint32_t MAX_P>
__device__ __forceinline__ void nc_moe_group_512_body(
    uint32_t* __restrict__ desc,
    const uint32_t* __restrict__ route,
    const uint32_t* __restrict__ slot_table,
    __half* __restrict__ x16,
    const float* __restrict__ z_in,
    uint32_t rows,
    uint32_t hidden,
    uint32_t top_k,
    uint32_t pairs_off_u32,
    uint32_t max_work,
    uint32_t n_launch_work
) {
    uint32_t tid = threadIdx.x;
    if (gridDim.x > 1u) {
        if (blockIdx.x > 0u) {
            uint32_t n4 = (rows * hidden) >> 2;
            uint32_t i = (blockIdx.x - 1u) * 512u + tid;
            const float4* x4 = reinterpret_cast<const float4*>(z_in);
            uint2* dst2 = reinterpret_cast<uint2*>(x16);
            for (; i < n4; i += (gridDim.x - 1u) * 512u) {
                float4 fv = __ldg(x4 + i);
                __half2 h0 = __float22half2_rn(make_float2(fv.x, fv.y));
                __half2 h1 = __float22half2_rn(make_float2(fv.z, fv.w));
                dst2[i] = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
            }
            return;
        }
    } else {
        uint32_t n4 = (rows * hidden) >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(z_in);
        uint2* dst2 = reinterpret_cast<uint2*>(x16);
        for (uint32_t i = tid; i < n4; i += 512u) {
            float4 fv = __ldg(x4 + i);
            __half2 h0 = __float22half2_rn(make_float2(fv.x, fv.y));
            __half2 h1 = __float22half2_rn(make_float2(fv.z, fv.w));
            dst2[i] = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
        }
    }

    __shared__ uint32_t s_cnt[512];
    __shared__ uint32_t s_cur[512];
    __shared__ uint32_t s_slot[512];
    __shared__ uint32_t s_wsum[16];
    __shared__ uint32_t s_osum[16];
    __shared__ uint32_t s_tot_nw;

    s_cnt[tid] = 0u;
    __syncthreads();

    uint32_t stride_words = 2u * top_k;
    uint32_t total_pairs = rows * top_k;
    for (uint32_t q = tid; q < total_pairs; q += 512u) {
        uint32_t r = q / top_k;
        uint32_t k = q - r * top_k;
        uint32_t e = route[static_cast<size_t>(r) * stride_words + k];
        if (e < 512u) atomicAdd(&s_cnt[e], 1u);
    }
    __syncthreads();

    uint32_t slot = slot_table[tid];
    s_slot[tid] = slot;
    uint32_t c = (slot != 0xFFFFFFFFu) ? s_cnt[tid] : 0u;
    uint32_t nw = (c + MAX_P - 1u) / MAX_P;

    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t w_inc = nw, o_inc = c;
    #pragma unroll
    for (uint32_t d = 1u; d < 32u; d <<= 1u) {
        uint32_t wu = __shfl_up_sync(0xFFFFFFFFu, w_inc, d);
        uint32_t ou = __shfl_up_sync(0xFFFFFFFFu, o_inc, d);
        if (lane >= d) {
            w_inc += wu;
            o_inc += ou;
        }
    }
    if (lane == 31u) {
        s_wsum[wid] = w_inc;
        s_osum[wid] = o_inc;
    }
    uint32_t wi0 = w_inc - nw;
    uint32_t off = o_inc - c;
    __syncthreads();

    if (wid == 0u) {
        uint32_t wn = (lane < 16u) ? s_wsum[lane] : 0u;
        uint32_t on = (lane < 16u) ? s_osum[lane] : 0u;
        uint32_t w_sc = wn, o_sc = on;
        #pragma unroll
        for (uint32_t d = 1u; d < 16u; d <<= 1u) {
            uint32_t wu = __shfl_up_sync(0xFFFFFFFFu, w_sc, d);
            uint32_t ou = __shfl_up_sync(0xFFFFFFFFu, o_sc, d);
            if (lane >= d) {
                w_sc += wu;
                o_sc += ou;
            }
        }
        if (lane < 16u) {
            s_wsum[lane] = w_sc - wn;
            s_osum[lane] = o_sc - on;
        }
        if (lane == 15u) s_tot_nw = w_sc;
    }
    __syncthreads();

    wi0 += s_wsum[wid];
    off += s_osum[wid];
    s_cur[tid] = off;

    uint32_t* work = desc;
    uint32_t* pairs = desc + pairs_off_u32;

    if (nw > 0u) {
        uint32_t wi = wi0;
        for (uint32_t p = 0u; p < c; p += MAX_P, ++wi) {
            if (wi < max_work) {
                work[wi * 4u + 0u] = slot;
                work[wi * 4u + 1u] = off + p;
                work[wi * 4u + 2u] = min(MAX_P, c - p);
                work[wi * 4u + 3u] = 0u;
            }
        }
    }
    uint32_t zero_lim = min(n_launch_work, max_work);
    for (uint32_t k = s_tot_nw + tid; k < zero_lim; k += 512u) {
        work[k * 4u + 0u] = 0u;
        work[k * 4u + 1u] = 0u;
        work[k * 4u + 2u] = 0u;
        work[k * 4u + 3u] = 0u;
    }
    __syncthreads();

    for (uint32_t q = tid; q < total_pairs; q += 512u) {
        uint32_t r = q / top_k;
        uint32_t k = q - r * top_k;
        uint32_t e = route[static_cast<size_t>(r) * stride_words + k];
        if (e < 512u && s_slot[e] != 0xFFFFFFFFu) {
            uint32_t pos = atomicAdd(&s_cur[e], 1u);
            pairs[pos] = q;
        }
    }
}

extern "C" __global__ void smalltide_nemochonk_moe_group_512_p32(
    uint32_t* __restrict__ desc,
    const uint32_t* __restrict__ route,
    const uint32_t* __restrict__ slot_table,
    __half* __restrict__ x16,
    const float* __restrict__ z_in,
    uint32_t rows,
    uint32_t hidden,
    uint32_t top_k,
    uint32_t pairs_off_u32,
    uint32_t max_work,
    uint32_t n_launch_work
) {
    nc_moe_group_512_body<32u>(desc, route, slot_table, x16, z_in, rows, hidden, top_k, pairs_off_u32, max_work, n_launch_work);
}

extern "C" __global__ void smalltide_nemochonk_moe_group_512_p64(
    uint32_t* __restrict__ desc,
    const uint32_t* __restrict__ route,
    const uint32_t* __restrict__ slot_table,
    __half* __restrict__ x16,
    const float* __restrict__ z_in,
    uint32_t rows,
    uint32_t hidden,
    uint32_t top_k,
    uint32_t pairs_off_u32,
    uint32_t max_work,
    uint32_t n_launch_work
) {
    nc_moe_group_512_body<64u>(desc, route, slot_table, x16, z_in, rows, hidden, top_k, pairs_off_u32, max_work, n_launch_work);
}

// 64-pair Single-Read, 1-Ahead Pipelined 32B-Sector Prefill MXFP4 W1 kernel (`np <= 64`):
// Each of the 4 warps owns 16 output rows and reads W1 EXACTLY ONCE (halving GDDR7 W1 traffic vs
// 2-half p64 & p32!) reusing each decoded E2M1 block across up to 4 x 16-pair tiles (`c0..c3`).
// Grid: `(n_launch_work, ceil(inter / 64), 1)`, Block: 128 (4 warps).
extern "C" __global__ __launch_bounds__(128, 4) void smalltide_nemochonk_moe_w1_mxfp4_p64(
    __half* __restrict__ mid16,
    const __half* __restrict__ x16,
    const uint8_t* __restrict__ pool,
    const uint32_t* __restrict__ work,
    const uint32_t* __restrict__ pairs,
    uint64_t slab_stride,
    uint32_t K,
    uint32_t N,
    uint32_t top_k
) {
    uint32_t wi = blockIdx.x;
    uint32_t np = work[wi * 4u + 2u];
    if (np == 0u) return;
    uint32_t slot = work[wi * 4u + 0u];
    uint32_t p0 = work[wi * 4u + 1u];

    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;

    __shared__ uint32_t s_pairs[64];
    __shared__ uint32_t s_xrow[64];
    __shared__ uint16_t s_out[4][16][16]; // 2,048 B: coalesced 32B-sector uint4 epilogue staging!
    if (tid < np) {
        uint32_t p = __ldg(pairs + p0 + tid);
        s_pairs[tid] = p;
        s_xrow[tid] = p / top_k;
    }
    __syncthreads();

    uint32_t n0 = blockIdx.y * 64u + wid * 16u;
    if (n0 >= N) return;

    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const bool grouped_mid = (hdr->_reserved[0] == 1u);
    const uint8_t* w_base = slab + hdr->w13_weight_offset;
    const uint8_t* s_base = slab + hdr->w13_scale_offset;
    size_t wrow = K >> 1;
    size_t srow = K >> 5;

    uint32_t g = lane >> 2;
    uint32_t t4 = lane & 3u;
    uint32_t nl = n0 + g;
    uint32_t nh = nl + 8u;
    bool blo = nl < N;
    bool bhi = nh < N;
    const uint8_t* w_lo = w_base + static_cast<size_t>(blo ? nl : 0u) * wrow;
    const uint8_t* w_hi = w_base + static_cast<size_t>(bhi ? nh : 0u) * wrow;
    const uint8_t* s_lo = s_base + static_cast<size_t>(blo ? nl : 0u) * srow;
    const uint8_t* s_hi = s_base + static_cast<size_t>(bhi ? nh : 0u) * srow;

    MmaTile16x16 c[4];
    #pragma unroll
    for (uint32_t pt = 0u; pt < 4u; ++pt) c[pt] = mma_zero();

    auto run_w1_blk = [&](uint32_t wl, uint32_t wh, float sl, float sh, uint32_t b) {
        uint32_t al[4], ah[4];
        nc_e2m1x8_to_f16x2_unscaled(wl, al[0], al[1], al[2], al[3]);
        nc_e2m1x8_to_f16x2_unscaled(wh, ah[0], ah[1], ah[2], ah[3]);

        uint32_t xoff = (b << 5) + t4 * 8u;
        #pragma unroll
        for (uint32_t pt = 0u; pt < 4u; ++pt) {
            uint32_t p_base = pt * 16u;
            if (p_base >= np) break;
            uint32_t m_cnt = np - p_base;
            bool ok0 = g < m_cnt;
            bool has_hi = (m_cnt > 8u);
            uint4 x0 = ok0 ? __ldg(reinterpret_cast<const uint4*>(x16 + static_cast<size_t>(s_xrow[p_base + g]) * K + xoff))
                           : make_uint4(0u, 0u, 0u, 0u);
            MmaTile16x16 t = mma_zero();
            if (!has_hi) {
                st_mma_m16n8k16_f16(t.v[0], t.v[1], t.v[2], t.v[3], al[0], ah[0], al[1], ah[1], x0.x, x0.y, 0.0f, 0.0f, 0.0f, 0.0f);
                st_mma_m16n8k16_f16(t.v[0], t.v[1], t.v[2], t.v[3], al[2], ah[2], al[3], ah[3], x0.z, x0.w, t.v[0], t.v[1], t.v[2], t.v[3]);
                c[pt].v[0] = fmaf(t.v[0], sl, c[pt].v[0]); c[pt].v[1] = fmaf(t.v[1], sl, c[pt].v[1]);
                c[pt].v[2] = fmaf(t.v[2], sh, c[pt].v[2]); c[pt].v[3] = fmaf(t.v[3], sh, c[pt].v[3]);
            } else {
                bool ok1 = (8u + g) < m_cnt;
                uint4 x1 = ok1 ? __ldg(reinterpret_cast<const uint4*>(x16 + static_cast<size_t>(s_xrow[p_base + 8u + g]) * K + xoff))
                               : make_uint4(0u, 0u, 0u, 0u);
                st_mma_16x16x16_f16(t, al[0], ah[0], al[1], ah[1], x0.x, x0.y, x1.x, x1.y);
                st_mma_16x16x16_f16(t, al[2], ah[2], al[3], ah[3], x0.z, x0.w, x1.z, x1.w);
                c[pt].v[0] = fmaf(t.v[0], sl, c[pt].v[0]); c[pt].v[1] = fmaf(t.v[1], sl, c[pt].v[1]);
                c[pt].v[4] = fmaf(t.v[4], sl, c[pt].v[4]); c[pt].v[5] = fmaf(t.v[5], sl, c[pt].v[5]);
                c[pt].v[2] = fmaf(t.v[2], sh, c[pt].v[2]); c[pt].v[3] = fmaf(t.v[3], sh, c[pt].v[3]);
                c[pt].v[6] = fmaf(t.v[6], sh, c[pt].v[6]); c[pt].v[7] = fmaf(t.v[7], sh, c[pt].v[7]);
            }
        }
    };

    uint32_t n_blk = K >> 5;
    if ((n_blk & 1u) == 0u && n_blk > 0u) {
        // 1-ahead software-pipelined 32B-sector loads (`uint2` x 4 lanes = 32B, non-allocating L1).
        uint32_t lane_base = lane & ~3u;
        uint32_t src_b0 = lane_base | (t4 >> 1);
        uint32_t src_b1 = lane_base | 2u | (t4 >> 1);
        uint2 vl = blo ? st_ld_noalloc_u2(reinterpret_cast<const uint2*>(w_lo + t4 * 8u)) : make_uint2(0u, 0u);
        uint2 vh = bhi ? st_ld_noalloc_u2(reinterpret_cast<const uint2*>(w_hi + t4 * 8u)) : make_uint2(0u, 0u);
        uint16_t sl2 = blo ? __ldg(reinterpret_cast<const uint16_t*>(s_lo)) : 0u;
        uint16_t sh2 = bhi ? __ldg(reinterpret_cast<const uint16_t*>(s_hi)) : 0u;
        for (uint32_t b = 0u; b < n_blk; b += 2u) {
            uint2 vl_nxt = make_uint2(0u, 0u), vh_nxt = make_uint2(0u, 0u);
            uint16_t sl2_nxt = 0u, sh2_nxt = 0u;
            uint32_t bn = b + 2u;
            if (bn < n_blk) {
                uint32_t woff_n = (bn << 4) + t4 * 8u;
                vl_nxt = blo ? st_ld_noalloc_u2(reinterpret_cast<const uint2*>(w_lo + woff_n)) : make_uint2(0u, 0u);
                vh_nxt = bhi ? st_ld_noalloc_u2(reinterpret_cast<const uint2*>(w_hi + woff_n)) : make_uint2(0u, 0u);
                sl2_nxt = blo ? __ldg(reinterpret_cast<const uint16_t*>(s_lo + bn)) : 0u;
                sh2_nxt = bhi ? __ldg(reinterpret_cast<const uint16_t*>(s_hi + bn)) : 0u;
            }

            uint32_t vl0x = __shfl_sync(0xFFFFFFFFu, vl.x, src_b0);
            uint32_t vl0y = __shfl_sync(0xFFFFFFFFu, vl.y, src_b0);
            uint32_t vh0x = __shfl_sync(0xFFFFFFFFu, vh.x, src_b0);
            uint32_t vh0y = __shfl_sync(0xFFFFFFFFu, vh.y, src_b0);
            uint32_t wl0 = (t4 & 1u) ? vl0y : vl0x;
            uint32_t wh0 = (t4 & 1u) ? vh0y : vh0x;

            uint32_t vl1x = __shfl_sync(0xFFFFFFFFu, vl.x, src_b1);
            uint32_t vl1y = __shfl_sync(0xFFFFFFFFu, vl.y, src_b1);
            uint32_t vh1x = __shfl_sync(0xFFFFFFFFu, vh.x, src_b1);
            uint32_t vh1y = __shfl_sync(0xFFFFFFFFu, vh.y, src_b1);
            uint32_t wl1 = (t4 & 1u) ? vl1y : vl1x;
            uint32_t wh1 = (t4 & 1u) ? vh1y : vh1x;

            run_w1_blk(wl0, wh0, decode_ue8m0(sl2 & 0xFFu), decode_ue8m0(sh2 & 0xFFu), b);
            run_w1_blk(wl1, wh1, decode_ue8m0(sl2 >> 8), decode_ue8m0(sh2 >> 8), b + 1u);

            vl = vl_nxt; vh = vh_nxt; sl2 = sl2_nxt; sh2 = sh2_nxt;
        }
    } else if (n_blk > 0u) {
        for (uint32_t b = 0u; b < n_blk; ++b) {
            uint32_t woff = (b << 4) + t4 * 4u;
            uint32_t wl = blo ? st_ld_noalloc_u32(reinterpret_cast<const uint32_t*>(w_lo + woff)) : 0u;
            uint32_t wh = bhi ? st_ld_noalloc_u32(reinterpret_cast<const uint32_t*>(w_hi + woff)) : 0u;
            float sl = blo ? decode_ue8m0(__ldg(s_lo + b)) : 0.0f;
            float sh = bhi ? decode_ue8m0(__ldg(s_hi + b)) : 0.0f;
            run_w1_blk(wl, wh, sl, sh, b);
        }
    }

    uint32_t cm0 = t4 * 2u, cm1 = cm0 + 1u, cm2 = 8u + cm0, cm3 = cm2 + 1u;
    uint32_t mr = lane >> 1;          // 0..15
    uint32_t c8 = (lane & 1u) * 8u;   // 0 or 8 (2 lanes x 16B = 32B coalesced sector!)
    auto to_h16 = [](float val) -> uint16_t {
        return __half_as_ushort(__float2half_rn(nc_clamped_relu2(val, 16.0f)));
    };
    #pragma unroll
    for (uint32_t pt = 0u; pt < 4u; ++pt) {
        uint32_t p_base = pt * 16u;
        if (p_base >= np) break;
        uint32_t m_cnt = min(16u, np - p_base);
        s_out[wid][cm0][g]      = to_h16(c[pt].v[0]);
        s_out[wid][cm1][g]      = to_h16(c[pt].v[1]);
        s_out[wid][cm0][g + 8u] = to_h16(c[pt].v[2]);
        s_out[wid][cm1][g + 8u] = to_h16(c[pt].v[3]);
        s_out[wid][cm2][g]      = to_h16(c[pt].v[4]);
        s_out[wid][cm3][g]      = to_h16(c[pt].v[5]);
        s_out[wid][cm2][g + 8u] = to_h16(c[pt].v[6]);
        s_out[wid][cm3][g + 8u] = to_h16(c[pt].v[7]);
        __syncwarp();
        if (mr < m_cnt) {
            uint32_t dst_row = grouped_mid ? (p0 + p_base + mr) : s_pairs[p_base + mr];
            *reinterpret_cast<uint4*>(mid16 + static_cast<size_t>(dst_row) * N + n0 + c8) =
                *reinterpret_cast<const uint4*>(&s_out[wid][mr][c8]);
        }
        __syncwarp();
    }
}

// 32-pair Prefill MXFP4 W1 kernel: reuses each decoded E2M1 weight block across up to 32 pairs
// (two 16x16x16 Tensor Core tiles per weight load -> 2x fewer weight loads & E2M1 decodes!).
// Grid: (n_launch_work, ceil(inter / 64), 1), Block: 128.
extern "C" __global__ void smalltide_nemochonk_moe_w1_mxfp4_p32(
    __half* __restrict__ mid16,
    const __half* __restrict__ x16,
    const uint8_t* __restrict__ pool,
    const uint32_t* __restrict__ work,
    const uint32_t* __restrict__ pairs,
    uint64_t slab_stride,
    uint32_t hidden,
    uint32_t inter,
    uint32_t top_k
) {
    uint32_t wi = blockIdx.x;
    uint32_t np = work[wi * 4u + 2u];
    if (np == 0u) return;
    if (np <= 16u) {
        nc_moe_mxfp4_body<true>(mid16, x16, pool, work, pairs, slab_stride, hidden, inter, top_k);
        return;
    }
    uint32_t slot = work[wi * 4u + 0u];
    uint32_t p0 = work[wi * 4u + 1u];
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t n0 = blockIdx.y * 64u + wid * 16u;
    if (n0 >= inter) return;

    __shared__ uint32_t s_pairs[32];
    if (tid < np) s_pairs[tid] = pairs[p0 + tid];
    __syncthreads();

    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint8_t* w_base = slab + hdr->w13_weight_offset;
    const uint8_t* s_base = slab + hdr->w13_scale_offset;
    uint32_t K = hidden, N = inter;
    uint32_t wrow = K >> 1;
    uint32_t srow = K >> 5;

    uint32_t g = lane >> 2;
    uint32_t t4 = lane & 3u;
    uint32_t nl = n0 + g;
    uint32_t nh = nl + 8u;
    bool blo = nl < N;
    bool bhi = nh < N;
    const uint8_t* w_lo = w_base + static_cast<size_t>(blo ? nl : 0u) * wrow;
    const uint8_t* w_hi = w_base + static_cast<size_t>(bhi ? nh : 0u) * wrow;
    const uint8_t* s_lo = s_base + static_cast<size_t>(blo ? nl : 0u) * srow;
    const uint8_t* s_hi = s_base + static_cast<size_t>(bhi ? nh : 0u) * srow;

    // 4 x-row pointers per thread: group 0 (pairs 0..15) and group 1 (pairs 16..31)
    uint32_t m0_lo = g, m0_hi = g + 8u;
    uint32_t m1_lo = 16u + g, m1_hi = 24u + g;
    bool ok10 = m1_lo < np;
    bool ok11 = m1_hi < np;
    const __half* ar00 = x16 + static_cast<size_t>(s_pairs[m0_lo] / top_k) * K;
    const __half* ar01 = x16 + static_cast<size_t>(s_pairs[m0_hi] / top_k) * K;
    const __half* ar10 = x16 + static_cast<size_t>(ok10 ? (s_pairs[m1_lo] / top_k) : 0u) * K;
    const __half* ar11 = x16 + static_cast<size_t>(ok11 ? (s_pairs[m1_hi] / top_k) : 0u) * K;
    bool skip_hi1 = (np <= 24u);

    MmaTile16x16 c0 = mma_zero();
    MmaTile16x16 c1 = mma_zero();
    uint32_t n_blk = K >> 5;
    auto run_w1_p32_blk = [&](uint32_t wl, uint32_t wh, float sl, float sh, uint32_t b) {
        uint32_t al[4], ah[4];
        nc_e2m1x8_to_f16x2_unscaled(wl, al[0], al[1], al[2], al[3]);
        nc_e2m1x8_to_f16x2_unscaled(wh, ah[0], ah[1], ah[2], ah[3]);

        uint32_t xoff = (b << 5) + t4 * 8u;
        uint4 x00 = __ldg(reinterpret_cast<const uint4*>(ar00 + xoff));
        uint4 x01 = __ldg(reinterpret_cast<const uint4*>(ar01 + xoff));
        uint4 x10 = ok10 ? __ldg(reinterpret_cast<const uint4*>(ar10 + xoff)) : make_uint4(0u, 0u, 0u, 0u);
        uint4 x11 = ok11 ? __ldg(reinterpret_cast<const uint4*>(ar11 + xoff)) : make_uint4(0u, 0u, 0u, 0u);

        MmaTile16x16 t0 = mma_zero();
        st_mma_16x16x16_f16(t0, al[0], ah[0], al[1], ah[1], x00.x, x00.y, x01.x, x01.y);
        st_mma_16x16x16_f16(t0, al[2], ah[2], al[3], ah[3], x00.z, x00.w, x01.z, x01.w);
        c0.v[0] = fmaf(t0.v[0], sl, c0.v[0]); c0.v[1] = fmaf(t0.v[1], sl, c0.v[1]);
        c0.v[4] = fmaf(t0.v[4], sl, c0.v[4]); c0.v[5] = fmaf(t0.v[5], sl, c0.v[5]);
        c0.v[2] = fmaf(t0.v[2], sh, c0.v[2]); c0.v[3] = fmaf(t0.v[3], sh, c0.v[3]);
        c0.v[6] = fmaf(t0.v[6], sh, c0.v[6]); c0.v[7] = fmaf(t0.v[7], sh, c0.v[7]);

        MmaTile16x16 t1 = mma_zero();
        if (skip_hi1) {
            st_mma_m16n8k16_f16(t1.v[0], t1.v[1], t1.v[2], t1.v[3], al[0], ah[0], al[1], ah[1], x10.x, x10.y, 0.0f, 0.0f, 0.0f, 0.0f);
            st_mma_m16n8k16_f16(t1.v[0], t1.v[1], t1.v[2], t1.v[3], al[2], ah[2], al[3], ah[3], x10.z, x10.w, t1.v[0], t1.v[1], t1.v[2], t1.v[3]);
            c1.v[0] = fmaf(t1.v[0], sl, c1.v[0]); c1.v[1] = fmaf(t1.v[1], sl, c1.v[1]);
            c1.v[2] = fmaf(t1.v[2], sh, c1.v[2]); c1.v[3] = fmaf(t1.v[3], sh, c1.v[3]);
        } else {
            st_mma_16x16x16_f16(t1, al[0], ah[0], al[1], ah[1], x10.x, x10.y, x11.x, x11.y);
            st_mma_16x16x16_f16(t1, al[2], ah[2], al[3], ah[3], x10.z, x10.w, x11.z, x11.w);
            c1.v[0] = fmaf(t1.v[0], sl, c1.v[0]); c1.v[1] = fmaf(t1.v[1], sl, c1.v[1]);
            c1.v[4] = fmaf(t1.v[4], sl, c1.v[4]); c1.v[5] = fmaf(t1.v[5], sl, c1.v[5]);
            c1.v[2] = fmaf(t1.v[2], sh, c1.v[2]); c1.v[3] = fmaf(t1.v[3], sh, c1.v[3]);
            c1.v[6] = fmaf(t1.v[6], sh, c1.v[6]); c1.v[7] = fmaf(t1.v[7], sh, c1.v[7]);
        }
    };
    if ((n_blk & 1u) == 0u && n_blk > 0u) {
        uint32_t lane_base = lane & ~3u;
        uint32_t src_b0 = lane_base | (t4 >> 1);
        uint32_t src_b1 = lane_base | 2u | (t4 >> 1);
        for (uint32_t b = 0u; b < n_blk; b += 2u) {
            uint32_t woff = (b << 4) + t4 * 8u;
            uint2 vl = blo ? st_ld_noalloc_u2(reinterpret_cast<const uint2*>(w_lo + woff)) : make_uint2(0u, 0u);
            uint2 vh = bhi ? st_ld_noalloc_u2(reinterpret_cast<const uint2*>(w_hi + woff)) : make_uint2(0u, 0u);
            uint16_t sl2 = blo ? __ldg(reinterpret_cast<const uint16_t*>(s_lo + b)) : 0u;
            uint16_t sh2 = bhi ? __ldg(reinterpret_cast<const uint16_t*>(s_hi + b)) : 0u;

            uint32_t vl0x = __shfl_sync(0xFFFFFFFFu, vl.x, src_b0);
            uint32_t vl0y = __shfl_sync(0xFFFFFFFFu, vl.y, src_b0);
            uint32_t vh0x = __shfl_sync(0xFFFFFFFFu, vh.x, src_b0);
            uint32_t vh0y = __shfl_sync(0xFFFFFFFFu, vh.y, src_b0);
            uint32_t wl0 = (t4 & 1u) ? vl0y : vl0x;
            uint32_t wh0 = (t4 & 1u) ? vh0y : vh0x;

            uint32_t vl1x = __shfl_sync(0xFFFFFFFFu, vl.x, src_b1);
            uint32_t vl1y = __shfl_sync(0xFFFFFFFFu, vl.y, src_b1);
            uint32_t vh1x = __shfl_sync(0xFFFFFFFFu, vh.x, src_b1);
            uint32_t vh1y = __shfl_sync(0xFFFFFFFFu, vh.y, src_b1);
            uint32_t wl1 = (t4 & 1u) ? vl1y : vl1x;
            uint32_t wh1 = (t4 & 1u) ? vh1y : vh1x;

            run_w1_p32_blk(wl0, wh0, decode_ue8m0(sl2 & 0xFFu), decode_ue8m0(sh2 & 0xFFu), b);
            run_w1_p32_blk(wl1, wh1, decode_ue8m0(sl2 >> 8), decode_ue8m0(sh2 >> 8), b + 1u);
        }
    } else if (n_blk > 0u) {
        for (uint32_t b = 0u; b < n_blk; ++b) {
            uint32_t woff = (b << 4) + t4 * 4u;
            uint32_t wl = blo ? st_ld_noalloc_u32(reinterpret_cast<const uint32_t*>(w_lo + woff)) : 0u;
            uint32_t wh = bhi ? st_ld_noalloc_u32(reinterpret_cast<const uint32_t*>(w_hi + woff)) : 0u;
            float sl = blo ? decode_ue8m0(__ldg(s_lo + b)) : 0.0f;
            float sh = bhi ? decode_ue8m0(__ldg(s_hi + b)) : 0.0f;
            run_w1_p32_blk(wl, wh, sl, sh, b);
        }
    }

    uint32_t cm0 = t4 * 2u, cm1 = cm0 + 1u, cm2 = 8u + cm0, cm3 = cm2 + 1u;
    auto write_elem = [&](uint32_t m_idx, uint32_t out_n, float val) {
        size_t dst_idx = static_cast<size_t>(s_pairs[m_idx]) * N + out_n;
        mid16[dst_idx] = __float2half_rn(nc_clamped_relu2(val, 16.0f));
    };
    if (blo) {
        write_elem(cm0, nl, c0.v[0]); write_elem(cm1, nl, c0.v[1]);
        write_elem(cm2, nl, c0.v[4]); write_elem(cm3, nl, c0.v[5]);
        if (16u + cm0 < np) write_elem(16u + cm0, nl, c1.v[0]);
        if (16u + cm1 < np) write_elem(16u + cm1, nl, c1.v[1]);
        if (!skip_hi1) {
            if (16u + cm2 < np) write_elem(16u + cm2, nl, c1.v[4]);
            if (16u + cm3 < np) write_elem(16u + cm3, nl, c1.v[5]);
        }
    }
    if (bhi) {
        write_elem(cm0, nh, c0.v[2]); write_elem(cm1, nh, c0.v[3]);
        write_elem(cm2, nh, c0.v[6]); write_elem(cm3, nh, c0.v[7]);
        if (16u + cm0 < np) write_elem(16u + cm0, nh, c1.v[2]);
        if (16u + cm1 < np) write_elem(16u + cm1, nh, c1.v[3]);
        if (!skip_hi1) {
            if (16u + cm2 < np) write_elem(16u + cm2, nh, c1.v[6]);
            if (16u + cm3 < np) write_elem(16u + cm3, nh, c1.v[7]);
        }
    }
}

// Zero-atomic Sparse Neuron-Major W2 engine (`hdr->_reserved[0] == 1`):
// - Grid: `(n_launch_work, ceil(hidden / 64), 1)` (120 active CTAs at `rows = 1`, up to 480 CTAs at `rows = 4`),
//   Block: 256 (`8` warps, `N_TILE = 64` outputs per CTA, 2 warps/scheduler even at 1 CTA/SM!).
// - Single-pass `256 x 16 = 4096`-neuron compaction uses a 16-bit `mask16` (only two `uint4` loads/thread)
//   and 2 `__syncthreads()`, with zero local-memory arrays (`8.03 KiB` shared memory total).
// - Inside each of the 8 warps (`wid in 0..8`), the 4 8-lane sub-warps (`sub = lane >> 3`, `col_tid = lane & 7`)
//   walk 4 ADJACENT active neurons (`idx + 0..3`, `idx += 4`) so `g = k >> 5` stays coherent across the
//   entire warp and each 8-lane sub-warp loads 1 exact 32-byte coalesced sector per active neuron!
template <uint32_t TILE_COLS = 64u>
__device__ __forceinline__ void nc_moe_w2_neuron_major_sparse(
    float* __restrict__ tmp,
    const __half* __restrict__ mid16,
    const uint8_t* __restrict__ slab,
    const ExpertSlabHeaderGpu* __restrict__ hdr,
    const uint32_t* __restrict__ exp_pairs,
    uint32_t np,
    uint32_t hidden,
    uint32_t inter,
    uint32_t tile_col0_override = 0xFFFFFFFFu,
    const uint16_t* __restrict__ nz_bm16_wi = nullptr
) {
    constexpr uint32_t LANES_PER_K = TILE_COLS / 8u;
    constexpr uint32_t SUBS = 32u / LANES_PER_K;
    constexpr uint32_t F4_COLS = TILE_COLS / 4u;

    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;

    __shared__ uint32_t s_warp_cnt[8];
    __shared__ union {
        uint16_t nz_k[4096];
        float4 red4[4][8][F4_COLS];
    } smem;

    const uint8_t* w2_base = slab + hdr->w2_weight_offset;
    const uint8_t* s2_base = slab + hdr->w2_scale_offset;
    size_t w2_k_stride = static_cast<size_t>(hidden >> 1);
    size_t s2_g_stride = static_cast<size_t>(hidden);

    uint32_t col_tid = lane & (LANES_PER_K - 1u);
    uint32_t sub = lane / LANES_PER_K;
    uint32_t tile_col0 = (tile_col0_override != 0xFFFFFFFFu) ? tile_col0_override : (blockIdx.y * TILE_COLS);
    uint32_t col_out = tile_col0 + col_tid * 8u;
    bool col_ok = (col_out < hidden);
    size_t w2_col_off = static_cast<size_t>(col_out >> 1);
    size_t s2_col_off = static_cast<size_t>(col_out);

    for (uint32_t r_base = 0u; r_base < np; r_base += 4u) {
        uint32_t r_cnt = min(4u, np - r_base);
        uint32_t q0 = __ldg(exp_pairs + r_base + 0u);
        uint32_t q1 = (r_cnt > 1u) ? __ldg(exp_pairs + r_base + 1u) : q0;
        uint32_t q2 = (r_cnt > 2u) ? __ldg(exp_pairs + r_base + 2u) : q0;
        uint32_t q3 = (r_cnt > 3u) ? __ldg(exp_pairs + r_base + 3u) : q0;

        const __half* mid0 = mid16 + static_cast<size_t>(q0) * inter;
        const __half* mid1 = mid16 + static_cast<size_t>(q1) * inter;
        const __half* mid2 = mid16 + static_cast<size_t>(q2) * inter;
        const __half* mid3 = mid16 + static_cast<size_t>(q3) * inter;

        float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float acc2[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float acc3[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        bool any_nz = false;
        uint32_t cur_g = 0xFFFFFFFFu;
        float sc[8];

        for (uint32_t k_chunk = 0u; k_chunk < inter; k_chunk += 4096u) {
            uint32_t chunk_len = min(4096u, inter - k_chunk);
            uint32_t k_rel = tid * 16u;
            uint32_t mask16 = 0u;
            if (nz_bm16_wi != nullptr && np <= 4u && inter == 4096u && k_chunk == 0u) {
                mask16 = static_cast<uint32_t>(__ldg(nz_bm16_wi + tid));
            } else if (k_rel < chunk_len) {
                uint32_t k_abs = k_chunk + k_rel;
                #pragma unroll
                for (uint32_t u = 0u; u < 2u; ++u) {
                    uint32_t off = u * 8u;
                    if (k_rel + off < chunk_len) {
                        uint4 om = __ldg(reinterpret_cast<const uint4*>(mid0 + k_abs + off));
                        if (r_cnt > 1u) {
                            uint4 v = __ldg(reinterpret_cast<const uint4*>(mid1 + k_abs + off));
                            om.x |= v.x; om.y |= v.y; om.z |= v.z; om.w |= v.w;
                        }
                        if (r_cnt > 2u) {
                            uint4 v = __ldg(reinterpret_cast<const uint4*>(mid2 + k_abs + off));
                            om.x |= v.x; om.y |= v.y; om.z |= v.z; om.w |= v.w;
                        }
                        if (r_cnt > 3u) {
                            uint4 v = __ldg(reinterpret_cast<const uint4*>(mid3 + k_abs + off));
                            om.x |= v.x; om.y |= v.y; om.z |= v.z; om.w |= v.w;
                        }
                        om.x &= 0x7FFF7FFFu; om.y &= 0x7FFF7FFFu; om.z &= 0x7FFF7FFFu; om.w &= 0x7FFF7FFFu;
                        uint32_t m8 = ((om.x & 0xFFFFu) ? 1u : 0u) | ((om.x >> 16) ? 2u : 0u)
                                    | ((om.y & 0xFFFFu) ? 4u : 0u) | ((om.y >> 16) ? 8u : 0u)
                                    | ((om.z & 0xFFFFu) ? 16u : 0u) | ((om.z >> 16) ? 32u : 0u)
                                    | ((om.w & 0xFFFFu) ? 64u : 0u) | ((om.w >> 16) ? 128u : 0u);
                        mask16 |= (m8 << off);
                    }
                }
            }
            uint32_t my_cnt = static_cast<uint32_t>(__popc(mask16));
            uint32_t warp_inc = my_cnt;
            #pragma unroll
            for (uint32_t d = 1u; d < 32u; d <<= 1u) {
                uint32_t u = __shfl_up_sync(0xFFFFFFFFu, warp_inc, d);
                if (lane >= d) warp_inc += u;
            }
            if (lane == 31u) s_warp_cnt[wid] = warp_inc;
            __syncthreads();

            uint32_t warp_off = 0u, nnz = 0u;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                uint32_t wc = s_warp_cnt[w];
                if (w < wid) warp_off += wc;
                nnz += wc;
            }
            uint32_t pos = warp_off + (warp_inc - my_cnt);
            while (mask16 != 0u) {
                uint32_t bit = static_cast<uint32_t>(__ffs(static_cast<int>(mask16)) - 1);
                smem.nz_k[pos++] = static_cast<uint16_t>(k_rel + bit);
                mask16 &= (mask16 - 1u);
            }
            __syncthreads();

            if (nnz == 0u) continue;
            any_nz = true;

            uint32_t per_warp = ((nnz + (8u * SUBS - 1u)) / (8u * SUBS)) * SUBS;
            uint32_t w_beg = min(wid * per_warp, nnz);
            uint32_t w_end = min(w_beg + per_warp, nnz);

            if (col_ok) {
                auto decode_sc8 = [&](uint2 raw_s) {
                    sc[0] = decode_ue8m0(raw_s.x & 0xFFu);
                    sc[1] = decode_ue8m0((raw_s.x >> 8) & 0xFFu);
                    sc[2] = decode_ue8m0((raw_s.x >> 16) & 0xFFu);
                    sc[3] = decode_ue8m0(raw_s.x >> 24);
                    sc[4] = decode_ue8m0(raw_s.y & 0xFFu);
                    sc[5] = decode_ue8m0((raw_s.y >> 8) & 0xFFu);
                    sc[6] = decode_ue8m0((raw_s.y >> 16) & 0xFFu);
                    sc[7] = decode_ue8m0(raw_s.y >> 24);
                };

                if (r_cnt == 1u) {
                    // Exact factored UE8M0 group scaling (power-of-2 sc[0..7] constant per 32-elem group ->
                    // 0 inner-loop fmuls!) + 4-ahead w2 prefetch hiding cold GDDR7 random-neuron latency.
                    float g0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    auto accum_single = [&](uint32_t w8, uint32_t k, float m0) {
                        uint32_t g = k >> 5;
                        if (g != cur_g) {
                            if (cur_g != 0xFFFFFFFFu) {
                                #pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j) {
                                    acc0[j] = fmaf(g0[j], sc[j], acc0[j]);
                                    g0[j] = 0.0f;
                                }
                            }
                            cur_g = g;
                            decode_sc8(__ldg(reinterpret_cast<const uint2*>(s2_base + static_cast<size_t>(g) * s2_g_stride + s2_col_off)));
                        }
                        float4 ev, od;
                        e2m1x8(w8, ev, od);
                        g0[0] = fmaf(m0, ev.x, g0[0]); g0[1] = fmaf(m0, od.x, g0[1]);
                        g0[2] = fmaf(m0, ev.y, g0[2]); g0[3] = fmaf(m0, od.y, g0[3]);
                        g0[4] = fmaf(m0, ev.z, g0[4]); g0[5] = fmaf(m0, od.z, g0[5]);
                        g0[6] = fmaf(m0, ev.w, g0[6]); g0[7] = fmaf(m0, od.w, g0[7]);
                    };
                    uint32_t idx = w_beg;
                    for (; idx + (4u * SUBS - 1u) < w_end; idx += 4u * SUBS) {
                        uint32_t ka = k_chunk + static_cast<uint32_t>(smem.nz_k[idx + sub]);
                        uint32_t kb = k_chunk + static_cast<uint32_t>(smem.nz_k[idx + SUBS + sub]);
                        uint32_t kc = k_chunk + static_cast<uint32_t>(smem.nz_k[idx + 2u * SUBS + sub]);
                        uint32_t kd = k_chunk + static_cast<uint32_t>(smem.nz_k[idx + 3u * SUBS + sub]);
                        uint32_t wa = st_ld_noalloc_u32(reinterpret_cast<const uint32_t*>(w2_base + static_cast<size_t>(ka) * w2_k_stride + w2_col_off));
                        uint32_t wb = st_ld_noalloc_u32(reinterpret_cast<const uint32_t*>(w2_base + static_cast<size_t>(kb) * w2_k_stride + w2_col_off));
                        uint32_t wc = st_ld_noalloc_u32(reinterpret_cast<const uint32_t*>(w2_base + static_cast<size_t>(kc) * w2_k_stride + w2_col_off));
                        uint32_t wd = st_ld_noalloc_u32(reinterpret_cast<const uint32_t*>(w2_base + static_cast<size_t>(kd) * w2_k_stride + w2_col_off));
                        float ma = __half2float(__ldg(mid0 + ka));
                        float mb = __half2float(__ldg(mid0 + kb));
                        float mc = __half2float(__ldg(mid0 + kc));
                        float md = __half2float(__ldg(mid0 + kd));
                        accum_single(wa, ka, ma);
                        accum_single(wb, kb, mb);
                        accum_single(wc, kc, mc);
                        accum_single(wd, kd, md);
                    }
                    for (; idx < w_end; idx += SUBS) {
                        uint32_t my_i = idx + sub;
                        if (my_i < w_end) {
                            uint32_t k = k_chunk + static_cast<uint32_t>(smem.nz_k[my_i]);
                            uint32_t w8 = st_ld_noalloc_u32(reinterpret_cast<const uint32_t*>(w2_base + static_cast<size_t>(k) * w2_k_stride + w2_col_off));
                            float m0 = __half2float(__ldg(mid0 + k));
                            accum_single(w8, k, m0);
                        }
                    }
                    if (cur_g != 0xFFFFFFFFu) {
                        #pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            acc0[j] = fmaf(g0[j], sc[j], acc0[j]);
                        }
                        cur_g = 0xFFFFFFFFu;
                    }
                } else {
                    auto accum_multi = [&](uint32_t w8, uint32_t k, float m0, float m1, float m2, float m3) {
                        uint32_t g = k >> 5;
                        if (g != cur_g) {
                            cur_g = g;
                            decode_sc8(__ldg(reinterpret_cast<const uint2*>(s2_base + static_cast<size_t>(g) * s2_g_stride + s2_col_off)));
                        }
                        float4 ev, od;
                        e2m1x8(w8, ev, od);
                        float dq0 = ev.x * sc[0], dq1 = od.x * sc[1];
                        float dq2 = ev.y * sc[2], dq3 = od.y * sc[3];
                        float dq4 = ev.z * sc[4], dq5 = od.z * sc[5];
                        float dq6 = ev.w * sc[6], dq7 = od.w * sc[7];

                        acc0[0] = fmaf(m0, dq0, acc0[0]); acc0[1] = fmaf(m0, dq1, acc0[1]);
                        acc0[2] = fmaf(m0, dq2, acc0[2]); acc0[3] = fmaf(m0, dq3, acc0[3]);
                        acc0[4] = fmaf(m0, dq4, acc0[4]); acc0[5] = fmaf(m0, dq5, acc0[5]);
                        acc0[6] = fmaf(m0, dq6, acc0[6]); acc0[7] = fmaf(m0, dq7, acc0[7]);

                        acc1[0] = fmaf(m1, dq0, acc1[0]); acc1[1] = fmaf(m1, dq1, acc1[1]);
                        acc1[2] = fmaf(m1, dq2, acc1[2]); acc1[3] = fmaf(m1, dq3, acc1[3]);
                        acc1[4] = fmaf(m1, dq4, acc1[4]); acc1[5] = fmaf(m1, dq5, acc1[5]);
                        acc1[6] = fmaf(m1, dq6, acc1[6]); acc1[7] = fmaf(m1, dq7, acc1[7]);

                        if (r_cnt > 2u) {
                            acc2[0] = fmaf(m2, dq0, acc2[0]); acc2[1] = fmaf(m2, dq1, acc2[1]);
                            acc2[2] = fmaf(m2, dq2, acc2[2]); acc2[3] = fmaf(m2, dq3, acc2[3]);
                            acc2[4] = fmaf(m2, dq4, acc2[4]); acc2[5] = fmaf(m2, dq5, acc2[5]);
                            acc2[6] = fmaf(m2, dq6, acc2[6]); acc2[7] = fmaf(m2, dq7, acc2[7]);
                        }
                        if (r_cnt > 3u) {
                            acc3[0] = fmaf(m3, dq0, acc3[0]); acc3[1] = fmaf(m3, dq1, acc3[1]);
                            acc3[2] = fmaf(m3, dq2, acc3[2]); acc3[3] = fmaf(m3, dq3, acc3[3]);
                            acc3[4] = fmaf(m3, dq4, acc3[4]); acc3[5] = fmaf(m3, dq5, acc3[5]);
                            acc3[6] = fmaf(m3, dq6, acc3[6]); acc3[7] = fmaf(m3, dq7, acc3[7]);
                        }
                    };
                    uint32_t idx = w_beg;
                    for (; idx + (4u * SUBS - 1u) < w_end; idx += 4u * SUBS) {
                        uint32_t ka = k_chunk + static_cast<uint32_t>(smem.nz_k[idx + sub]);
                        uint32_t kb = k_chunk + static_cast<uint32_t>(smem.nz_k[idx + SUBS + sub]);
                        uint32_t kc = k_chunk + static_cast<uint32_t>(smem.nz_k[idx + 2u * SUBS + sub]);
                        uint32_t kd = k_chunk + static_cast<uint32_t>(smem.nz_k[idx + 3u * SUBS + sub]);
                        uint32_t wa = st_ld_noalloc_u32(reinterpret_cast<const uint32_t*>(w2_base + static_cast<size_t>(ka) * w2_k_stride + w2_col_off));
                        uint32_t wb = st_ld_noalloc_u32(reinterpret_cast<const uint32_t*>(w2_base + static_cast<size_t>(kb) * w2_k_stride + w2_col_off));
                        uint32_t wc = st_ld_noalloc_u32(reinterpret_cast<const uint32_t*>(w2_base + static_cast<size_t>(kc) * w2_k_stride + w2_col_off));
                        uint32_t wd = st_ld_noalloc_u32(reinterpret_cast<const uint32_t*>(w2_base + static_cast<size_t>(kd) * w2_k_stride + w2_col_off));
                        float m0a = __half2float(__ldg(mid0 + ka));
                        float m1a = __half2float(__ldg(mid1 + ka));
                        float m2a = (r_cnt > 2u) ? __half2float(__ldg(mid2 + ka)) : 0.0f;
                        float m3a = (r_cnt > 3u) ? __half2float(__ldg(mid3 + ka)) : 0.0f;
                        float m0b = __half2float(__ldg(mid0 + kb));
                        float m1b = __half2float(__ldg(mid1 + kb));
                        float m2b = (r_cnt > 2u) ? __half2float(__ldg(mid2 + kb)) : 0.0f;
                        float m3b = (r_cnt > 3u) ? __half2float(__ldg(mid3 + kb)) : 0.0f;
                        accum_multi(wa, ka, m0a, m1a, m2a, m3a);
                        accum_multi(wb, kb, m0b, m1b, m2b, m3b);
                        float m0c = __half2float(__ldg(mid0 + kc));
                        float m1c = __half2float(__ldg(mid1 + kc));
                        float m2c = (r_cnt > 2u) ? __half2float(__ldg(mid2 + kc)) : 0.0f;
                        float m3c = (r_cnt > 3u) ? __half2float(__ldg(mid3 + kc)) : 0.0f;
                        float m0d = __half2float(__ldg(mid0 + kd));
                        float m1d = __half2float(__ldg(mid1 + kd));
                        float m2d = (r_cnt > 2u) ? __half2float(__ldg(mid2 + kd)) : 0.0f;
                        float m3d = (r_cnt > 3u) ? __half2float(__ldg(mid3 + kd)) : 0.0f;
                        accum_multi(wc, kc, m0c, m1c, m2c, m3c);
                        accum_multi(wd, kd, m0d, m1d, m2d, m3d);
                    }
                    for (; idx < w_end; idx += SUBS) {
                        uint32_t my_i = idx + sub;
                        if (my_i < w_end) {
                            uint32_t k = k_chunk + static_cast<uint32_t>(smem.nz_k[my_i]);
                            uint32_t w8 = st_ld_noalloc_u32(reinterpret_cast<const uint32_t*>(w2_base + static_cast<size_t>(k) * w2_k_stride + w2_col_off));
                            float m0 = __half2float(__ldg(mid0 + k));
                            float m1 = __half2float(__ldg(mid1 + k));
                            float m2 = (r_cnt > 2u) ? __half2float(__ldg(mid2 + k)) : 0.0f;
                            float m3 = (r_cnt > 3u) ? __half2float(__ldg(mid3 + k)) : 0.0f;
                            accum_multi(w8, k, m0, m1, m2, m3);
                        }
                    }
                }
            }
            if (k_chunk + 4096u < inter) __syncthreads();
        }

        uint32_t r = tid / F4_COLS;
        uint32_t f4_i = tid & (F4_COLS - 1u);
        uint32_t out_c = tile_col0 + f4_i * 4u;
        if (!any_nz) {
            if (r < r_cnt && out_c < hidden) {
                uint32_t qr = __ldg(exp_pairs + r_base + r);
                *reinterpret_cast<float4*>(tmp + static_cast<size_t>(qr) * hidden + out_c) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            if (r_base + 4u < np) __syncthreads();
            continue;
        }

        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            if constexpr (SUBS == 4u) {
                acc0[j] += __shfl_xor_sync(0xFFFFFFFFu, acc0[j], 8);
            }
            acc0[j] += __shfl_xor_sync(0xFFFFFFFFu, acc0[j], 16);
            if (r_cnt > 1u) {
                if constexpr (SUBS == 4u) {
                    acc1[j] += __shfl_xor_sync(0xFFFFFFFFu, acc1[j], 8);
                }
                acc1[j] += __shfl_xor_sync(0xFFFFFFFFu, acc1[j], 16);
            }
            if (r_cnt > 2u) {
                if constexpr (SUBS == 4u) {
                    acc2[j] += __shfl_xor_sync(0xFFFFFFFFu, acc2[j], 8);
                }
                acc2[j] += __shfl_xor_sync(0xFFFFFFFFu, acc2[j], 16);
            }
            if (r_cnt > 3u) {
                if constexpr (SUBS == 4u) {
                    acc3[j] += __shfl_xor_sync(0xFFFFFFFFu, acc3[j], 8);
                }
                acc3[j] += __shfl_xor_sync(0xFFFFFFFFu, acc3[j], 16);
            }
        }
        __syncthreads();

        if (lane < LANES_PER_K) {
            smem.red4[0][wid][lane * 2u + 0u] = make_float4(acc0[0], acc0[1], acc0[2], acc0[3]);
            smem.red4[0][wid][lane * 2u + 1u] = make_float4(acc0[4], acc0[5], acc0[6], acc0[7]);
            if (r_cnt > 1u) {
                smem.red4[1][wid][lane * 2u + 0u] = make_float4(acc1[0], acc1[1], acc1[2], acc1[3]);
                smem.red4[1][wid][lane * 2u + 1u] = make_float4(acc1[4], acc1[5], acc1[6], acc1[7]);
            }
            if (r_cnt > 2u) {
                smem.red4[2][wid][lane * 2u + 0u] = make_float4(acc2[0], acc2[1], acc2[2], acc2[3]);
                smem.red4[2][wid][lane * 2u + 1u] = make_float4(acc2[4], acc2[5], acc2[6], acc2[7]);
            }
            if (r_cnt > 3u) {
                smem.red4[3][wid][lane * 2u + 0u] = make_float4(acc3[0], acc3[1], acc3[2], acc3[3]);
                smem.red4[3][wid][lane * 2u + 1u] = make_float4(acc3[4], acc3[5], acc3[6], acc3[7]);
            }
        }
        __syncthreads();

        if (r < r_cnt && out_c < hidden) {
            float4 s0 = smem.red4[r][0][f4_i], s1 = smem.red4[r][1][f4_i];
            float4 s2 = smem.red4[r][2][f4_i], s3 = smem.red4[r][3][f4_i];
            float4 s4 = smem.red4[r][4][f4_i], s5 = smem.red4[r][5][f4_i];
            float4 s6 = smem.red4[r][6][f4_i], s7 = smem.red4[r][7][f4_i];
            uint32_t qr = __ldg(exp_pairs + r_base + r);
            *reinterpret_cast<float4*>(tmp + static_cast<size_t>(qr) * hidden + out_c) = make_float4(
                ((s0.x + s1.x) + (s2.x + s3.x)) + ((s4.x + s5.x) + (s6.x + s7.x)),
                ((s0.y + s1.y) + (s2.y + s3.y)) + ((s4.y + s5.y) + (s6.y + s7.y)),
                ((s0.z + s1.z) + (s2.z + s3.z)) + ((s4.z + s5.z) + (s6.z + s7.z)),
                ((s0.w + s1.w) + (s2.w + s3.w)) + ((s4.w + s5.w) + (s6.w + s7.w))
            );
        }
        if (r_base + 4u < np) __syncthreads();
    }
}

// Grid: (n_launch_work, ceil(hidden / 64), 1), Block: 256.
extern "C" __global__ void smalltide_nemochonk_moe_w2_mxfp4_grouped(
    float* __restrict__ tmp,
    const __half* __restrict__ mid16,
    const uint8_t* __restrict__ pool,
    const uint32_t* __restrict__ work,
    const uint32_t* __restrict__ pairs,
    uint64_t slab_stride,
    uint32_t hidden,
    uint32_t inter,
    uint32_t top_k,
    const uint64_t* __restrict__ host_slabs
) {
    st_pdl_wait();
    uint32_t wi = blockIdx.x;
    uint32_t np = work[wi * 4u + 2u];
    if (np == 0u) return;
    uint32_t slot = work[wi * 4u + 0u];
    uint32_t exp_id = work[wi * 4u + 3u];
    const uint8_t* slab = nc_resolve_slab(pool, host_slabs, slab_stride, slot, exp_id);
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    if (hdr->_reserved[0] == 1u) {
        uint32_t p0 = work[wi * 4u + 1u];
        nc_moe_w2_neuron_major_sparse<64u>(tmp, mid16, slab, hdr, pairs + p0, np, hidden, inter);
        return;
    }
    nc_moe_mxfp4_body<false>(tmp, mid16, pool, work, pairs, slab_stride, inter, hidden, top_k, 0u, 0xFFFFFFFFu, nullptr, 0.0f, host_slabs);
}

// Bitmask-consuming W2 (`np <= 4`, `inter == 4096`): reads pre-built 512B bitmask from W1
// instead of redundantly scanning 8-32 KB of `mid16`, with 64-col tiles (`grid.y = 12`)!
extern "C" __global__ void smalltide_nemochonk_moe_w2_mxfp4_grouped_bm(
    float* __restrict__ tmp,
    const __half* __restrict__ mid16,
    const uint8_t* __restrict__ pool,
    const uint32_t* __restrict__ work,
    const uint32_t* __restrict__ pairs,
    const uint16_t* __restrict__ nz_bm16,
    uint64_t slab_stride,
    uint32_t hidden,
    uint32_t inter,
    uint32_t top_k,
    const uint64_t* __restrict__ host_slabs
) {
    st_pdl_wait();
    uint32_t wi = blockIdx.x;
    uint32_t np = work[wi * 4u + 2u];
    if (np == 0u) return;
    uint32_t slot = work[wi * 4u + 0u];
    uint32_t exp_id = work[wi * 4u + 3u];
    const uint8_t* slab = nc_resolve_slab(pool, host_slabs, slab_stride, slot, exp_id);
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    if (hdr->_reserved[0] == 1u) {
        uint32_t p0 = work[wi * 4u + 1u];
        const uint16_t* bm_wi = (nz_bm16 != nullptr && np <= 4u && inter == 4096u)
            ? (nz_bm16 + static_cast<size_t>(wi) * 256u)
            : nullptr;
        nc_moe_w2_neuron_major_sparse<64u>(tmp, mid16, slab, hdr, pairs + p0, np, hidden, inter, 0xFFFFFFFFu, bm_wi);
        return;
    }
    nc_moe_mxfp4_body<false>(tmp, mid16, pool, work, pairs, slab_stride, inter, hidden, top_k, 0u, 0xFFFFFFFFu, nullptr, 0.0f, host_slabs);
}

extern "C" __global__ void smalltide_nemochonk_moe_w2_mxfp4_prefill(
    float* __restrict__ tmp,
    const __half* __restrict__ mid16,
    const uint8_t* __restrict__ pool,
    const uint32_t* __restrict__ work,
    const uint32_t* __restrict__ pairs,
    uint64_t slab_stride,
    uint32_t hidden,
    uint32_t inter,
    uint32_t top_k
) {
        // Each descriptor spans at most 16 pairs. Schedule adjacent four-row
    // groups concurrently to reuse the same W2 columns in cache. Each group
    // retains the original sparse reduction order and owns disjoint outputs.
    uint32_t wi = blockIdx.x / 4u;
    uint32_t first = (blockIdx.x % 4u) * 4u;
    uint32_t np = work[wi * 4u + 2u];
    if (first >= np) return;
    uint32_t slot = work[wi * 4u + 0u];
    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    if (hdr->_reserved[0] == 1u) {
        uint32_t p0 = work[wi * 4u + 1u];
        for (uint32_t r0 = first; r0 < np; r0 += 16u) {
            nc_moe_w2_neuron_major_sparse(tmp, mid16, slab, hdr, pairs + p0 + r0, min(4u, np - r0), hidden, inter);
            if (r0 + 16u < np) __syncthreads();
        }
        return;
    }
    if ((blockIdx.x & 3u) >= 2u) return; // Row-major slabs handle pairs [0..16) in sub 0 and [16..32) in sub 1.
    nc_moe_mxfp4_body<false, true>(tmp, mid16, pool, work, pairs, slab_stride, inter, hidden, top_k);
}

// Shared SMEM buffer for N_TILE = 256 Tensor Core prefill W2 (`21.75 KiB` total, 0 bank conflicts).
struct NcMoeW2Tc256Smem {
    uint32_t pairs[64];
    uint16_t mid[64][40];   // 5,120 B (stride 40 = 80 B, 16-byte aligned)
    uint16_t w16[32][264];  // 16,896 B (stride 264 = 528 B, 16-byte aligned, 0 ldmatrix bank conflicts)
};

// Tensor Core `m16n8k16` prefill W2 kernel directly on `v1` neuron-major slabs (`1 <= np <= 32`).
// N_TILE = 256 cols/CTA (`grid.y = ceil(hidden / 256) = 3`): cuts `mid16` reads by 4x vs N_TILE=64,
// streams `w2` with full 128B cache-line `st_ld_noalloc_u4` bursts, maps all 8 warps across 8 x 32-col
// tiles (ZERO split-K reduction, ~64 regs/thread!), and stages coalesced `float4` epilogue through `smem.w16`.
template <bool CONTIGUOUS_MID = false>
__device__ __forceinline__ void nc_moe_w2_neuron_major_tc_p32(
    float* __restrict__ tmp,
    const __half* __restrict__ mid16,
    const uint8_t* __restrict__ slab,
    const ExpertSlabHeaderGpu* __restrict__ hdr,
    const uint32_t* __restrict__ exp_pairs,
    uint32_t p0,
    uint32_t np,
    uint32_t hidden,
    uint32_t inter,
    NcMoeW2Tc256Smem& smem
) {
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t g = lane >> 2;
    uint32_t t4 = lane & 3u;
    uint32_t mat = lane >> 3;
    uint32_t row_in = lane & 7u;

    if (tid < np) smem.pairs[tid] = __ldg(exp_pairs + tid);
    __syncthreads();

    const uint8_t* w2_base = slab + hdr->w2_weight_offset;
    const uint8_t* s2_base = slab + hdr->w2_scale_offset;
    const size_t w2_k_stride = static_cast<size_t>(hidden >> 1);
    const size_t s2_g_stride = static_cast<size_t>(hidden);

    const uint32_t tile_col0 = blockIdx.y * 256u;
    const uint32_t warp_col_base = wid * 32u;

    const uint32_t k_loc = tid >> 3;   // 0..31 for loading 32 rows x 256 cols of W2
    const uint32_t c32 = tid & 7u;     // 0..7 -> 32 cols = 16 bytes = 1 uint4 (8 threads = 128B full line!)
    const bool c32_ok = (tile_col0 + c32 * 32u) < hidden;
    const size_t w2_c_off = static_cast<size_t>((tile_col0 + c32 * 32u) >> 1);

    const uint32_t p_loc = tid >> 2;   // 0..31 (for tid < 128)
    const uint32_t k8 = tid & 3u;      // 0..3 -> 8 halfs = 1 uint4

    const bool has_hi0 = (np > 8u);
    const bool has_p1 = (np > 16u);
    const bool has_hi1 = (np > 24u);

    MmaTile16x16 c0[2], c1[2];
    #pragma unroll
    for (uint32_t ct = 0u; ct < 2u; ++ct) {
        c0[ct] = mma_zero();
        c1[ct] = mma_zero();
    }

    const uint32_t n_blk = inter >> 5;
    for (uint32_t gb = 0u; gb < n_blk; ++gb) {
        uint32_t nz = 0u;
        if (tid < 128u) {
            if (p_loc < np) {
                uint32_t mid_row = CONTIGUOUS_MID ? (p0 + p_loc) : smem.pairs[p_loc];
                uint4 v = __ldg(reinterpret_cast<const uint4*>(
                    mid16 + static_cast<size_t>(mid_row) * inter + (gb << 5) + k8 * 8u));
                *reinterpret_cast<uint4*>(&smem.mid[p_loc][k8 * 8u]) = v;
                nz = (v.x | v.y | v.z | v.w) & 0x7FFF7FFFu;
            } else {
                *reinterpret_cast<uint4*>(&smem.mid[p_loc][k8 * 8u]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (!__syncthreads_or(nz != 0u)) continue;

        uint4 w32 = c32_ok
            ? st_ld_noalloc_u4(reinterpret_cast<const uint4*>(w2_base + static_cast<size_t>((gb << 5) + k_loc) * w2_k_stride + w2_c_off))
            : make_uint4(0u, 0u, 0u, 0u);
        uint32_t d0, d1, d2, d3;
        nc_e2m1x8_to_f16x2_unscaled(w32.x, d0, d1, d2, d3);
        *reinterpret_cast<uint4*>(&smem.w16[k_loc][c32 * 32u + 0u]) = make_uint4(d0, d1, d2, d3);
        nc_e2m1x8_to_f16x2_unscaled(w32.y, d0, d1, d2, d3);
        *reinterpret_cast<uint4*>(&smem.w16[k_loc][c32 * 32u + 8u]) = make_uint4(d0, d1, d2, d3);
        nc_e2m1x8_to_f16x2_unscaled(w32.z, d0, d1, d2, d3);
        *reinterpret_cast<uint4*>(&smem.w16[k_loc][c32 * 32u + 16u]) = make_uint4(d0, d1, d2, d3);
        nc_e2m1x8_to_f16x2_unscaled(w32.w, d0, d1, d2, d3);
        *reinterpret_cast<uint4*>(&smem.w16[k_loc][c32 * 32u + 24u]) = make_uint4(d0, d1, d2, d3);
        __syncthreads();

        const uint8_t* s_row = s2_base + static_cast<size_t>(gb) * s2_g_stride;
        #pragma unroll
        for (uint32_t ct = 0u; ct < 2u; ++ct) {
            uint32_t col_w = warp_col_base + ct * 16u;
            if (tile_col0 + col_w >= hidden) continue;
            uint32_t col_lo = tile_col0 + col_w + g;
            uint32_t col_hi = col_lo + 8u;
            float sl = (col_lo < hidden) ? decode_ue8m0(__ldg(s_row + col_lo)) : 0.0f;
            float sh = (col_hi < hidden) ? decode_ue8m0(__ldg(s_row + col_hi)) : 0.0f;

            MmaTile16x16 t0 = mma_zero();
            MmaTile16x16 t1 = mma_zero();
            #pragma unroll
            for (uint32_t k0 = 0u; k0 < 32u; k0 += 16u) {
                uint32_t a0, a1, a2, a3;
                nc_ldmatrix_x4_trans(a0, a1, a2, a3, &smem.w16[k0 + ((mat >> 1) * 8u) + row_in][col_w + ((mat & 1u) * 8u)]);
                uint32_t b00 = *reinterpret_cast<const uint32_t*>(&smem.mid[g][k0 + t4 * 2u]);
                uint32_t b01 = *reinterpret_cast<const uint32_t*>(&smem.mid[g][k0 + 8u + t4 * 2u]);
                if (has_hi0) {
                    uint32_t b10 = *reinterpret_cast<const uint32_t*>(&smem.mid[8u + g][k0 + t4 * 2u]);
                    uint32_t b11 = *reinterpret_cast<const uint32_t*>(&smem.mid[8u + g][k0 + 8u + t4 * 2u]);
                    st_mma_16x16x16_f16(t0, a0, a1, a2, a3, b00, b01, b10, b11);
                } else {
                    st_mma_m16n8k16_f16(t0.v[0], t0.v[1], t0.v[2], t0.v[3], a0, a1, a2, a3, b00, b01, t0.v[0], t0.v[1], t0.v[2], t0.v[3]);
                }
                if (has_p1) {
                    uint32_t b20 = *reinterpret_cast<const uint32_t*>(&smem.mid[16u + g][k0 + t4 * 2u]);
                    uint32_t b21 = *reinterpret_cast<const uint32_t*>(&smem.mid[16u + g][k0 + 8u + t4 * 2u]);
                    if (has_hi1) {
                        uint32_t b30 = *reinterpret_cast<const uint32_t*>(&smem.mid[24u + g][k0 + t4 * 2u]);
                        uint32_t b31 = *reinterpret_cast<const uint32_t*>(&smem.mid[24u + g][k0 + 8u + t4 * 2u]);
                        st_mma_16x16x16_f16(t1, a0, a1, a2, a3, b20, b21, b30, b31);
                    } else {
                        st_mma_m16n8k16_f16(t1.v[0], t1.v[1], t1.v[2], t1.v[3], a0, a1, a2, a3, b20, b21, t1.v[0], t1.v[1], t1.v[2], t1.v[3]);
                    }
                }
            }
            c0[ct].v[0] = fmaf(t0.v[0], sl, c0[ct].v[0]); c0[ct].v[1] = fmaf(t0.v[1], sl, c0[ct].v[1]);
            c0[ct].v[2] = fmaf(t0.v[2], sh, c0[ct].v[2]); c0[ct].v[3] = fmaf(t0.v[3], sh, c0[ct].v[3]);
            if (has_hi0) {
                c0[ct].v[4] = fmaf(t0.v[4], sl, c0[ct].v[4]); c0[ct].v[5] = fmaf(t0.v[5], sl, c0[ct].v[5]);
                c0[ct].v[6] = fmaf(t0.v[6], sh, c0[ct].v[6]); c0[ct].v[7] = fmaf(t0.v[7], sh, c0[ct].v[7]);
            }
            if (has_p1) {
                c1[ct].v[0] = fmaf(t1.v[0], sl, c1[ct].v[0]); c1[ct].v[1] = fmaf(t1.v[1], sl, c1[ct].v[1]);
                c1[ct].v[2] = fmaf(t1.v[2], sh, c1[ct].v[2]); c1[ct].v[3] = fmaf(t1.v[3], sh, c1[ct].v[3]);
                if (has_hi1) {
                    c1[ct].v[4] = fmaf(t1.v[4], sl, c1[ct].v[4]); c1[ct].v[5] = fmaf(t1.v[5], sl, c1[ct].v[5]);
                    c1[ct].v[6] = fmaf(t1.v[6], sh, c1[ct].v[6]); c1[ct].v[7] = fmaf(t1.v[7], sh, c1[ct].v[7]);
                }
            }
        }
        __syncthreads();
    }

    // Coalesced float4 epilogue staged through `smem.w16` (16,896 B >= 8*32*16*4 = 16,384 B, 0 extra SMEM!).
    float (*s_out)[32][16] = reinterpret_cast<float (*)[32][16]>(&smem.w16[0][0]);
    uint32_t cm0 = t4 * 2u, cm1 = cm0 + 1u, cm2 = 8u + cm0, cm3 = cm2 + 1u;
    uint32_t r_sub = lane >> 2;
    uint32_t c4 = (lane & 3u) * 4u;
    #pragma unroll
    for (uint32_t ct = 0u; ct < 2u; ++ct) {
        uint32_t col_w = warp_col_base + ct * 16u;
        if (tile_col0 + col_w >= hidden) continue;
        s_out[wid][cm0][g]      = c0[ct].v[0]; s_out[wid][cm1][g]      = c0[ct].v[1];
        s_out[wid][cm0][g + 8u] = c0[ct].v[2]; s_out[wid][cm1][g + 8u] = c0[ct].v[3];
        if (has_hi0) {
            s_out[wid][cm2][g]      = c0[ct].v[4]; s_out[wid][cm3][g]      = c0[ct].v[5];
            s_out[wid][cm2][g + 8u] = c0[ct].v[6]; s_out[wid][cm3][g + 8u] = c0[ct].v[7];
        }
        if (has_p1) {
            s_out[wid][16u + cm0][g]      = c1[ct].v[0]; s_out[wid][16u + cm1][g]      = c1[ct].v[1];
            s_out[wid][16u + cm0][g + 8u] = c1[ct].v[2]; s_out[wid][16u + cm1][g + 8u] = c1[ct].v[3];
            if (has_hi1) {
                s_out[wid][16u + cm2][g]      = c1[ct].v[4]; s_out[wid][16u + cm3][g]      = c1[ct].v[5];
                s_out[wid][16u + cm2][g + 8u] = c1[ct].v[6]; s_out[wid][16u + cm3][g + 8u] = c1[ct].v[7];
            }
        }
        __syncwarp();
        uint32_t dst_col = tile_col0 + col_w + c4;
        for (uint32_t r0 = 0u; r0 < np; r0 += 8u) {
            uint32_t mr = r0 + r_sub;
            if (mr < np) {
                *reinterpret_cast<float4*>(tmp + static_cast<size_t>(smem.pairs[mr]) * hidden + dst_col) =
                    *reinterpret_cast<const float4*>(&s_out[wid][mr][c4]);
            }
        }
        __syncwarp();
    }
}

// Grid: (n_launch_work, ceil(hidden / 256), 1), Block: 256.
// Hybrid prefill W2 for `p32` descriptors (`np <= 32`, N_TILE = 256):
// - `v1` neuron-major slabs: Tensor Core `m16n8k16` (256 cols/CTA) for `np > 4`, 4x64 sparse scalar for `np <= 4`.
// - `v0` row-major slabs: 4x64 `nc_moe_mxfp4_body` over pair halves `[0..16)` and `[16..32)`.
extern "C" __global__ __launch_bounds__(256, 2) void smalltide_nemochonk_moe_w2_mxfp4_p32(
    float* __restrict__ tmp,
    const __half* __restrict__ mid16,
    const uint8_t* __restrict__ pool,
    const uint32_t* __restrict__ work,
    const uint32_t* __restrict__ pairs,
    uint64_t slab_stride,
    uint32_t hidden,
    uint32_t inter,
    uint32_t top_k
) {
    __shared__ NcMoeW2Tc256Smem tc_smem;
    uint32_t wi = blockIdx.x;
    uint32_t np = work[wi * 4u + 2u];
    if (np == 0u) return;
    uint32_t slot = work[wi * 4u + 0u];
    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    if (hdr->_reserved[0] == 1u) {
        uint32_t p0 = work[wi * 4u + 1u];
        if (np > 4u) {
            nc_moe_w2_neuron_major_tc_p32<false>(tmp, mid16, slab, hdr, pairs + p0, p0, np, hidden, inter, tc_smem);
        } else {
            #pragma unroll 1
            for (uint32_t sc = 0u; sc < 4u; ++sc) {
                uint32_t c0 = blockIdx.y * 256u + sc * 64u;
                if (c0 < hidden) {
                    if (sc > 0u) __syncthreads();
                    nc_moe_w2_neuron_major_sparse<64u>(tmp, mid16, slab, hdr, pairs + p0, np, hidden, inter, c0);
                }
            }
        }
        return;
    }
    for (uint32_t sc = 0u; sc < 4u; ++sc) {
        uint32_t c0 = blockIdx.y * 256u + sc * 64u;
        if (c0 < hidden) {
            if (sc > 0u) __syncthreads();
            nc_moe_mxfp4_body<false, false>(tmp, mid16, pool, work, pairs, slab_stride, inter, hidden, top_k, 0u, c0);
            if (np > 16u) {
                __syncthreads();
                nc_moe_mxfp4_body<false, false>(tmp, mid16, pool, work, pairs, slab_stride, inter, hidden, top_k, 1u, c0);
            }
        }
    }
}

// 1-Ahead Overlapped 64-pair `v1` neuron-major W2 Tensor Core kernel (`33 <= np <= 64`, `N_TILE = 256`, `Block = 256`):
// - Reads contiguous expert-grouped `mid16[(p0 + p_loc) * inter]` (0 scatter/TLB thrashing!).
// - Overlaps BOTH `mid16` and `w2` (128B full-line `st_ld_noalloc_u4`) loads of `gb+1` with the 32 MMAs of `gb`
//   and drops the redundant `__syncthreads_or` barrier (`384 -> 256` barriers/CTA)!
// - Stages coalesced `float4` writes to `tmp` through `smem.w16` (8x less `tmp` write amplification!).
__device__ __forceinline__ void nc_moe_w2_neuron_major_tc_p64(
    float* __restrict__ tmp,
    const __half* __restrict__ mid16,
    const uint8_t* __restrict__ slab,
    const ExpertSlabHeaderGpu* __restrict__ hdr,
    const uint32_t* __restrict__ exp_pairs,
    uint32_t p0,
    uint32_t np,
    uint32_t hidden,
    uint32_t inter,
    NcMoeW2Tc256Smem& smem
) {
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t g = lane >> 2;
    uint32_t t4 = lane & 3u;
    uint32_t mat = lane >> 3;
    uint32_t row_in = lane & 7u;

    if (tid < np) smem.pairs[tid] = __ldg(exp_pairs + tid);
    __syncthreads();

    const uint8_t* w2_base = slab + hdr->w2_weight_offset;
    const uint8_t* s2_base = slab + hdr->w2_scale_offset;
    const size_t w2_k_stride = static_cast<size_t>(hidden >> 1);
    const size_t s2_g_stride = static_cast<size_t>(hidden);

    const uint32_t tile_col0 = blockIdx.y * 256u;
    const uint32_t cg = wid & 3u;
    const uint32_t half_id = wid >> 2;
    const uint32_t warp_col_base = cg * 64u;

    const uint32_t k_loc = tid >> 3;   // 0..31
    const uint32_t c32 = tid & 7u;     // 0..7 -> 32 cols = 16 bytes = 1 uint4 (128B full cache line!)
    const bool c32_ok = (tile_col0 + c32 * 32u) < hidden;
    const size_t w2_c_off = static_cast<size_t>((tile_col0 + c32 * 32u) >> 1);

    const uint32_t p_loc = tid >> 2;   // 0..63 (all 256 threads load 64x32 in 1 uint4/thread!)
    const uint32_t k8 = tid & 3u;
    const bool p_ok = (p_loc < np);
    const __half* mid_ptr = mid16 + static_cast<size_t>(p0 + p_loc) * inter + k8 * 8u;

    const uint32_t p_base = half_id * 32u;
    const uint32_t m_cnt = (half_id == 0u) ? 32u : (np - 32u);
    const bool has_hi0 = (m_cnt > 8u);
    const bool has_p1 = (m_cnt > 16u);
    const bool has_hi1 = (m_cnt > 24u);

    MmaTile16x16 c0[4], c1[4];
    #pragma unroll
    for (uint32_t ct = 0u; ct < 4u; ++ct) {
        c0[ct] = mma_zero();
        c1[ct] = mma_zero();
    }

    const uint32_t n_blk = inter >> 5;
    if (n_blk > 0u) {
        uint4 mid_v = p_ok
            ? __ldg(reinterpret_cast<const uint4*>(mid_ptr))
            : make_uint4(0u, 0u, 0u, 0u);
        uint4 w32 = c32_ok
            ? st_ld_noalloc_u4(reinterpret_cast<const uint4*>(w2_base + static_cast<size_t>(k_loc) * w2_k_stride + w2_c_off))
            : make_uint4(0u, 0u, 0u, 0u);

        for (uint32_t gb = 0u; gb < n_blk; ++gb) {
            *reinterpret_cast<uint4*>(&smem.mid[p_loc][k8 * 8u]) = mid_v;
            uint32_t d0, d1, d2, d3;
            nc_e2m1x8_to_f16x2_unscaled(w32.x, d0, d1, d2, d3);
            *reinterpret_cast<uint4*>(&smem.w16[k_loc][c32 * 32u + 0u]) = make_uint4(d0, d1, d2, d3);
            nc_e2m1x8_to_f16x2_unscaled(w32.y, d0, d1, d2, d3);
            *reinterpret_cast<uint4*>(&smem.w16[k_loc][c32 * 32u + 8u]) = make_uint4(d0, d1, d2, d3);
            nc_e2m1x8_to_f16x2_unscaled(w32.z, d0, d1, d2, d3);
            *reinterpret_cast<uint4*>(&smem.w16[k_loc][c32 * 32u + 16u]) = make_uint4(d0, d1, d2, d3);
            nc_e2m1x8_to_f16x2_unscaled(w32.w, d0, d1, d2, d3);
            *reinterpret_cast<uint4*>(&smem.w16[k_loc][c32 * 32u + 24u]) = make_uint4(d0, d1, d2, d3);
            __syncthreads();

            // 1-ahead prefetch of BOTH `mid16` and `w2` for `gb + 1` overlapping all 32 Tensor Core MMAs!
            uint32_t gbn = gb + 1u;
            uint4 mid_nxt = make_uint4(0u, 0u, 0u, 0u);
            uint4 w32_nxt = make_uint4(0u, 0u, 0u, 0u);
            if (gbn < n_blk) {
                if (p_ok) mid_nxt = __ldg(reinterpret_cast<const uint4*>(mid_ptr + (gbn << 5)));
                if (c32_ok) w32_nxt = st_ld_noalloc_u4(reinterpret_cast<const uint4*>(
                    w2_base + static_cast<size_t>((gbn << 5) + k_loc) * w2_k_stride + w2_c_off));
            }

            const uint8_t* s_row = s2_base + static_cast<size_t>(gb) * s2_g_stride;
            #pragma unroll
            for (uint32_t ct = 0u; ct < 4u; ++ct) {
                uint32_t col_w = warp_col_base + ct * 16u;
                if (tile_col0 + col_w >= hidden) continue;
                uint32_t col_lo = tile_col0 + col_w + g;
                uint32_t col_hi = col_lo + 8u;
                float sl = (col_lo < hidden) ? decode_ue8m0(__ldg(s_row + col_lo)) : 0.0f;
                float sh = (col_hi < hidden) ? decode_ue8m0(__ldg(s_row + col_hi)) : 0.0f;

                MmaTile16x16 t0 = mma_zero();
                MmaTile16x16 t1 = mma_zero();
                #pragma unroll
                for (uint32_t k0 = 0u; k0 < 32u; k0 += 16u) {
                    uint32_t a0, a1, a2, a3;
                    nc_ldmatrix_x4_trans(a0, a1, a2, a3, &smem.w16[k0 + ((mat >> 1) * 8u) + row_in][col_w + ((mat & 1u) * 8u)]);
                    uint32_t b00 = *reinterpret_cast<const uint32_t*>(&smem.mid[p_base + g][k0 + t4 * 2u]);
                    uint32_t b01 = *reinterpret_cast<const uint32_t*>(&smem.mid[p_base + g][k0 + 8u + t4 * 2u]);
                    if (has_hi0) {
                        uint32_t b10 = *reinterpret_cast<const uint32_t*>(&smem.mid[p_base + 8u + g][k0 + t4 * 2u]);
                        uint32_t b11 = *reinterpret_cast<const uint32_t*>(&smem.mid[p_base + 8u + g][k0 + 8u + t4 * 2u]);
                        st_mma_16x16x16_f16(t0, a0, a1, a2, a3, b00, b01, b10, b11);
                    } else {
                        st_mma_m16n8k16_f16(t0.v[0], t0.v[1], t0.v[2], t0.v[3], a0, a1, a2, a3, b00, b01, t0.v[0], t0.v[1], t0.v[2], t0.v[3]);
                    }
                    if (has_p1) {
                        uint32_t b20 = *reinterpret_cast<const uint32_t*>(&smem.mid[p_base + 16u + g][k0 + t4 * 2u]);
                        uint32_t b21 = *reinterpret_cast<const uint32_t*>(&smem.mid[p_base + 16u + g][k0 + 8u + t4 * 2u]);
                        if (has_hi1) {
                            uint32_t b30 = *reinterpret_cast<const uint32_t*>(&smem.mid[p_base + 24u + g][k0 + t4 * 2u]);
                            uint32_t b31 = *reinterpret_cast<const uint32_t*>(&smem.mid[p_base + 24u + g][k0 + 8u + t4 * 2u]);
                            st_mma_16x16x16_f16(t1, a0, a1, a2, a3, b20, b21, b30, b31);
                        } else {
                            st_mma_m16n8k16_f16(t1.v[0], t1.v[1], t1.v[2], t1.v[3], a0, a1, a2, a3, b20, b21, t1.v[0], t1.v[1], t1.v[2], t1.v[3]);
                        }
                    }
                }
                c0[ct].v[0] = fmaf(t0.v[0], sl, c0[ct].v[0]); c0[ct].v[1] = fmaf(t0.v[1], sl, c0[ct].v[1]);
                c0[ct].v[2] = fmaf(t0.v[2], sh, c0[ct].v[2]); c0[ct].v[3] = fmaf(t0.v[3], sh, c0[ct].v[3]);
                if (has_hi0) {
                    c0[ct].v[4] = fmaf(t0.v[4], sl, c0[ct].v[4]); c0[ct].v[5] = fmaf(t0.v[5], sl, c0[ct].v[5]);
                    c0[ct].v[6] = fmaf(t0.v[6], sh, c0[ct].v[6]); c0[ct].v[7] = fmaf(t0.v[7], sh, c0[ct].v[7]);
                }
                if (has_p1) {
                    c1[ct].v[0] = fmaf(t1.v[0], sl, c1[ct].v[0]); c1[ct].v[1] = fmaf(t1.v[1], sl, c1[ct].v[1]);
                    c1[ct].v[2] = fmaf(t1.v[2], sh, c1[ct].v[2]); c1[ct].v[3] = fmaf(t1.v[3], sh, c1[ct].v[3]);
                    if (has_hi1) {
                        c1[ct].v[4] = fmaf(t1.v[4], sl, c1[ct].v[4]); c1[ct].v[5] = fmaf(t1.v[5], sl, c1[ct].v[5]);
                        c1[ct].v[6] = fmaf(t1.v[6], sh, c1[ct].v[6]); c1[ct].v[7] = fmaf(t1.v[7], sh, c1[ct].v[7]);
                    }
                }
            }
            __syncthreads();
            mid_v = mid_nxt;
            w32 = w32_nxt;
        }
    }

    // Coalesced float4 epilogue staged through `smem.w16` (16,896 B >= 8*32*16*4 = 16,384 B, 0 extra SMEM!).
    float (*s_out)[32][16] = reinterpret_cast<float (*)[32][16]>(&smem.w16[0][0]);
    uint32_t cm0 = t4 * 2u, cm1 = cm0 + 1u, cm2 = 8u + cm0, cm3 = cm2 + 1u;
    uint32_t r_sub = lane >> 2;
    uint32_t c4 = (lane & 3u) * 4u;
    #pragma unroll
    for (uint32_t ct = 0u; ct < 4u; ++ct) {
        uint32_t col_w = warp_col_base + ct * 16u;
        if (tile_col0 + col_w >= hidden) continue;
        s_out[wid][cm0][g]      = c0[ct].v[0]; s_out[wid][cm1][g]      = c0[ct].v[1];
        s_out[wid][cm0][g + 8u] = c0[ct].v[2]; s_out[wid][cm1][g + 8u] = c0[ct].v[3];
        if (has_hi0) {
            s_out[wid][cm2][g]      = c0[ct].v[4]; s_out[wid][cm3][g]      = c0[ct].v[5];
            s_out[wid][cm2][g + 8u] = c0[ct].v[6]; s_out[wid][cm3][g + 8u] = c0[ct].v[7];
        }
        if (has_p1) {
            s_out[wid][16u + cm0][g]      = c1[ct].v[0]; s_out[wid][16u + cm1][g]      = c1[ct].v[1];
            s_out[wid][16u + cm0][g + 8u] = c1[ct].v[2]; s_out[wid][16u + cm1][g + 8u] = c1[ct].v[3];
            if (has_hi1) {
                s_out[wid][16u + cm2][g]      = c1[ct].v[4]; s_out[wid][16u + cm3][g]      = c1[ct].v[5];
                s_out[wid][16u + cm2][g + 8u] = c1[ct].v[6]; s_out[wid][16u + cm3][g + 8u] = c1[ct].v[7];
            }
        }
        __syncwarp();
        uint32_t dst_col = tile_col0 + col_w + c4;
        for (uint32_t r0 = 0u; r0 < m_cnt; r0 += 8u) {
            uint32_t mr = r0 + r_sub;
            if (mr < m_cnt) {
                *reinterpret_cast<float4*>(tmp + static_cast<size_t>(smem.pairs[p_base + mr]) * hidden + dst_col) =
                    *reinterpret_cast<const float4*>(&s_out[wid][mr][c4]);
            }
        }
        __syncwarp();
    }
}

// Grid: (n_launch_work, ceil(hidden / 256), 1), Block: 256 (21.75 KiB SMEM!).
// Hybrid 64-pair prefill W2 (`1 <= np <= 64`, N_TILE = 256):
// - `v1` neuron-major: `tc_p64` (`33<=np<=64`) and `tc_p32<true>` (`1<=np<=32`, contiguous `mid16[p0 + m]`, 0 sparse SMEM!).
// - `v0` row-major: loops 4x64 col tiles x 16-pair sub-tiles via `nc_moe_mxfp4_body`.
extern "C" __global__ __launch_bounds__(256, 2) void smalltide_nemochonk_moe_w2_mxfp4_p64(
    float* __restrict__ tmp,
    const __half* __restrict__ mid16,
    const uint8_t* __restrict__ pool,
    const uint32_t* __restrict__ work,
    const uint32_t* __restrict__ pairs,
    uint64_t slab_stride,
    uint32_t hidden,
    uint32_t inter,
    uint32_t top_k
) {
    __shared__ NcMoeW2Tc256Smem tc_smem;
    uint32_t wi = blockIdx.x;
    uint32_t np = work[wi * 4u + 2u];
    if (np == 0u) return;
    uint32_t slot = work[wi * 4u + 0u];
    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    if (hdr->_reserved[0] == 1u) {
        uint32_t p0 = work[wi * 4u + 1u];
        if (np > 32u) {
            nc_moe_w2_neuron_major_tc_p64(tmp, mid16, slab, hdr, pairs + p0, p0, np, hidden, inter, tc_smem);
        } else {
            nc_moe_w2_neuron_major_tc_p32<true>(tmp, mid16, slab, hdr, pairs + p0, p0, np, hidden, inter, tc_smem);
        }
        return;
    }
    for (uint32_t sc = 0u; sc < 4u; ++sc) {
        uint32_t c0 = blockIdx.y * 256u + sc * 64u;
        if (c0 < hidden) {
            for (uint32_t sub = 0u; sub * 16u < np; ++sub) {
                if (sc > 0u || sub > 0u) __syncthreads();
                nc_moe_mxfp4_body<false, false>(tmp, mid16, pool, work, pairs, slab_stride, inter, hidden, top_k, sub, c0);
            }
        }
    }
}

// Grid: (rows, 1, 1), Block: 256.
// Reduces `tmp[(r * top_k + k) * hidden + d] * renorm * w_k` and applies 1-centered RMSNorm.
extern "C" __global__ void smalltide_nemochonk_moe_reduce_norm_f32(
    float* __restrict__ out,
    const float* __restrict__ tmp,
    const uint32_t* __restrict__ route,
    const uint32_t* __restrict__ renorm_slot_table,
    const float* __restrict__ norm_w,
    uint32_t rows,
    uint32_t hidden,
    uint32_t top_k,
    float eps
) {
    uint32_t r = blockIdx.x;
    if (r >= rows || top_k > 32u) return;
    uint32_t tid = threadIdx.x;

    __shared__ float s_ew[32];
    __shared__ float s_w[8];

    bool aligned4 = ((hidden & 3u) == 0u)
        && ((reinterpret_cast<uintptr_t>(tmp) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(norm_w) & 15u) == 0u);

    float4 wreg[3];
    if (aligned4 && hidden <= 3072u) {
        uint32_t h4 = hidden >> 2;
        const float4* pw = reinterpret_cast<const float4*>(norm_w);
        #pragma unroll
        for (uint32_t c = 0u; c < 3u; ++c) {
            uint32_t i = tid + c * 256u;
            wreg[c] = (i < h4) ? __ldg(pw + i) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    st_pdl_wait();

    {
        const uint32_t* ids = route + static_cast<size_t>(r) * (2u * top_k);
        const float* wts = reinterpret_cast<const float*>(ids + top_k);
        if (renorm_slot_table == nullptr) {
            if (tid < top_k) {
                s_ew[tid] = __ldg(wts + tid);
            }
        } else if (top_k <= 32u) {
            if (tid < 32u) {
                float wk = (tid < top_k) ? __ldg(wts + tid) : 0.0f;
                bool alive = (tid < top_k) && (__ldg(renorm_slot_table + __ldg(ids + tid)) != 0xFFFFFFFFu);
                float tot = wave32_sum(wk);
                float ex = wave32_sum(alive ? wk : 0.0f);
                if (tid < top_k) {
                    float renorm = (ex > 1e-12f) ? (tot / ex) : 0.0f;
                    s_ew[tid] = alive ? (wk * renorm) : 0.0f;
                }
            }
        } else if (tid == 0u) {
            float tot = 0.0f, ex = 0.0f;
            uint32_t mask = 0u;
            for (uint32_t k = 0u; k < top_k; ++k) {
                float wk = wts[k];
                tot += wk;
                if (renorm_slot_table[ids[k]] != 0xFFFFFFFFu) {
                    ex += wk;
                    mask |= (1u << k);
                }
            }
            float renorm = (ex > 1e-12f) ? (tot / ex) : 0.0f;
            for (uint32_t k = 0u; k < top_k; ++k) {
                s_ew[k] = ((mask >> k) & 1u) ? (wts[k] * renorm) : 0.0f;
            }
        }
    }
    __syncthreads();

    const float* tmp_r = tmp + static_cast<size_t>(r) * top_k * hidden;
    float* out_r = out + static_cast<size_t>(r) * hidden;

    if (aligned4 && hidden <= 3072u) {
        uint32_t h4 = hidden >> 2;
        const float4* t4 = reinterpret_cast<const float4*>(tmp_r);
        float4* o4 = reinterpret_cast<float4*>(out_r);
        float4 acc[3];
        float sq = 0.0f;
        #pragma unroll
        for (uint32_t c = 0u; c < 3u; ++c) {
            uint32_t i = tid + c * 256u;
            float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (i < h4) {
                for (uint32_t k = 0u; k < top_k; ++k) {
                    float wk = s_ew[k];
                    if (wk != 0.0f) {
                        float4 v = __ldg(t4 + static_cast<size_t>(k) * h4 + i);
                        a.x = fmaf(wk, v.x, a.x);
                        a.y = fmaf(wk, v.y, a.y);
                        a.z = fmaf(wk, v.z, a.z);
                        a.w = fmaf(wk, v.w, a.w);
                    }
                }
                sq = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, sq))));
            }
            acc[c] = a;
        }
        float inv = rsqrtf(nc_block256_sum(sq, s_w) / static_cast<float>(hidden) + eps);
        #pragma unroll
        for (uint32_t c = 0u; c < 3u; ++c) {
            uint32_t i = tid + c * 256u;
            if (i < h4) {
                float4 wv = wreg[c];
                float4 a = acc[c];
                o4[i] = make_float4(
                    a.x * inv * wv.x, a.y * inv * wv.y, a.z * inv * wv.z, a.w * inv * wv.w
                );
            }
        }
        return;
    }

    float sq = 0.0f;
    for (uint32_t d = tid; d < hidden; d += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            float wk = s_ew[k];
            if (wk != 0.0f) acc = fmaf(wk, tmp_r[static_cast<size_t>(k) * hidden + d], acc);
        }
        out_r[d] = acc;
        sq = fmaf(acc, acc, sq);
    }
    float inv = rsqrtf(nc_block256_sum(sq, s_w) / static_cast<float>(hidden) + eps);
    for (uint32_t d = tid; d < hidden; d += blockDim.x) {
        out_r[d] = out_r[d] * inv * norm_w[d];
    }
}

// ---------------------------------------------------------------------------
// 6. MTP Input Prep
// ---------------------------------------------------------------------------

// Grid: (2, rows, 1), Block: 256.
// side=0 writes `RMSNorm(emb_in, norm_e_w)` into `out_cat[r, 0..hidden]`,
// side=1 writes `RMSNorm(h_in, norm_h_w)` into `out_cat[r, hidden..2*hidden]`.
extern "C" __global__ void smalltide_nemochonk_mtp_input_norm_cat_f32(
    float* __restrict__ out_cat,
    const float* __restrict__ emb_in,
    const float* __restrict__ h_in,
    const float* __restrict__ norm_e_w,
    const float* __restrict__ norm_h_w,
    uint32_t rows,
    uint32_t hidden,
    float eps
) {
    uint32_t side = blockIdx.x;
    uint32_t r = blockIdx.y;
    if (side >= 2u || r >= rows) return;
    uint32_t tid = threadIdx.x;

    const float* src = ((side == 0u) ? emb_in : h_in) + static_cast<size_t>(r) * hidden;
    const float* nw = (side == 0u) ? norm_e_w : norm_h_w;
    float* dst = out_cat + (static_cast<size_t>(r) * 2u + side) * hidden;
    st_pdl_wait();

    __shared__ float s_w[8];
    bool aligned4 = ((hidden & 3u) == 0u)
        && ((reinterpret_cast<uintptr_t>(out_cat) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(nw) & 15u) == 0u);

    if (aligned4 && hidden <= 3072u) {
        uint32_t h4 = hidden >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(src);
        const float4* w4 = reinterpret_cast<const float4*>(nw);
        float4* o4 = reinterpret_cast<float4*>(dst);

        float4 vreg[3];
        float sq = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 3u; ++k) {
            uint32_t i = tid + k * 256u;
            if (i < h4) {
                float4 v = __ldg(x4 + i);
                vreg[k] = v;
                sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
            }
        }
        float inv = rsqrtf(nc_block256_sum(sq, s_w) / static_cast<float>(hidden) + eps);
        #pragma unroll
        for (uint32_t k = 0u; k < 3u; ++k) {
            uint32_t i = tid + k * 256u;
            if (i < h4) {
                float4 wv = __ldg(w4 + i);
                float4 v = vreg[k];
                o4[i] = make_float4(v.x * inv * wv.x, v.y * inv * wv.y, v.z * inv * wv.z, v.w * inv * wv.w);
            }
        }
        return;
    }

    float sq = 0.0f;
    for (uint32_t d = tid; d < hidden; d += blockDim.x) {
        float v = src[d];
        sq = fmaf(v, v, sq);
    }
    float inv = rsqrtf(nc_block256_sum(sq, s_w) / static_cast<float>(hidden) + eps);
    for (uint32_t d = tid; d < hidden; d += blockDim.x) {
        dst[d] = src[d] * inv * nw[d];
    }
}

// ---------------------------------------------------------------------------
// 7. Zero-Sync GPU MTP Draft & Verify Helpers (0 VRAM extra, sm_80/89/120)
// ---------------------------------------------------------------------------

// Zero-copy Host-Pinned BF16 embedding gather driven directly by GPU token IDs (`0` VRAM, `0` CPU sync!).
// Grid: (count, ceil(hidden / 1024), 1), Block: 256.
extern "C" __global__ void smalltide_nemochonk_embed_from_dev_id_bf16(
    float* __restrict__ out,
    const uint16_t* __restrict__ emb_bf16,
    const uint32_t* __restrict__ token_ids,
    uint32_t count,
    uint32_t hidden,
    uint32_t vocab_cap
) {
    uint32_t r = blockIdx.x;
    if (r >= count) return;
    st_pdl_wait();
    uint32_t tok = token_ids[r];
    if (tok >= vocab_cap) tok = 0u;
    const uint16_t* src = emb_bf16 + static_cast<size_t>(tok) * hidden;
    float* dst = out + static_cast<size_t>(r) * hidden;
    uint32_t tid = threadIdx.x;
    uint32_t d4 = blockIdx.y * 256u + tid;
    uint32_t h4 = hidden >> 2;
    if (((hidden & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(src) & 7u) == 0u)
        && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
        if (d4 < h4) {
            uint2 w = *reinterpret_cast<const uint2*>(src + (d4 << 2));
            *reinterpret_cast<float4*>(dst + (d4 << 2)) = decode_bf16x4(w);
        }
        return;
    }
    uint32_t d = blockIdx.y * 1024u + tid;
    for (uint32_t j = 0u; j < 4u; ++j) {
        uint32_t idx = d + j * 256u;
        if (idx < hidden) {
            dst[idx] = __uint_as_float(static_cast<uint32_t>(src[idx]) << 16);
        }
    }
}

// GPU-side exact `finalize_scaled_probs_min_p` + `sample_from_probs` on `logits_filter_rows` output (`cap <= 256`).
// Writes sampled token ID into `out_token[0]` and normalized `q` distribution `[cnt, ids[cap], probs[cap]]`
// into `out_q_slot` so multi-step stochastic MTP drafting chains directly into trunk verify with ZERO CPU syncs!
// Grid: (1, 1, 1), Block: 256.
extern "C" __global__ void smalltide_nemochonk_sample_filtered_topp_minp(
    uint32_t* __restrict__ out_token,
    uint32_t* __restrict__ out_q_slot,
    const uint32_t* __restrict__ in_cnt,
    const uint32_t* __restrict__ in_ids,
    const float* __restrict__ in_vals,
    const float* __restrict__ logits_fallback,
    uint32_t vocab,
    uint32_t cap,
    float inv_t,
    float top_p,
    uint32_t top_k,
    float min_p,
    float uniform_u
) {
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    st_pdl_wait();

    __shared__ float s_val[256];
    __shared__ uint32_t s_idx[256];
    __shared__ float s_cdf[256];
    __shared__ float s_w[8];
    __shared__ uint32_t s_wi[8];

    uint32_t cnt = in_cnt[0];
    if (cnt == 0u || cnt > cap || cap > 256u) {
        // Rare filter overflow/empty fallback: emit exact argmax as a valid 1-point draft distribution.
        float best_v = -3.4028234e38f;
        uint32_t best_i = 0u;
        for (uint32_t i = tid; i < vocab; i += 256u) {
            float v = __ldg(logits_fallback + i);
            if (v > best_v) {
                best_v = v;
                best_i = i;
            }
        }
        #pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            s_w[wid] = best_v;
            s_wi[wid] = best_i;
        }
        __syncthreads();
        if (tid == 0u) {
            float bv = s_w[0];
            uint32_t bi = s_wi[0];
            for (uint32_t w = 1u; w < 8u; ++w) {
                if (s_w[w] > bv || (s_w[w] == bv && s_wi[w] < bi)) {
                    bv = s_w[w];
                    bi = s_wi[w];
                }
            }
            out_token[0] = bi;
            out_q_slot[0] = 1u;
            out_q_slot[1u] = bi;
            out_q_slot[1u + cap] = __float_as_uint(1.0f);
        }
        return;
    }

    float my_v = (tid < cnt) ? (in_vals[tid] * inv_t) : -3.4028234e38f;
    uint32_t my_i = (tid < cnt) ? in_ids[tid] : 0xFFFFFFFFu;
    s_val[tid] = my_v;
    s_idx[tid] = my_i;

    // Block-wide max_s and best_id (tie-break: smaller token ID).
    float bv = my_v;
    uint32_t bi = my_i;
    #pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0u) {
        s_w[wid] = bv;
        s_wi[wid] = bi;
    }
    __syncthreads();
    if (tid == 0u) {
        float mv = s_w[0];
        uint32_t mi = s_wi[0];
        for (uint32_t w = 1u; w < 8u; ++w) {
            if (s_w[w] > mv || (s_w[w] == mv && s_wi[w] < mi)) {
                mv = s_w[w];
                mi = s_wi[w];
            }
        }
        s_w[0] = mv;
        s_wi[0] = mi;
    }
    __syncthreads();
    float max_s = s_w[0];
    uint32_t best_id = s_wi[0];

    if (min_p >= 1.0f) {
        if (tid == 0u) {
            out_token[0] = best_id;
            out_q_slot[0] = 1u;
            out_q_slot[1u] = best_id;
            out_q_slot[1u + cap] = __float_as_uint(1.0f);
        }
        return;
    }

    if (min_p > 0.0f) {
        float min_s = max_s + logf(min_p);
        if (tid < cnt && my_v < min_s && my_i != best_id) {
            s_val[tid] = -3.4028234e38f;
            s_idx[tid] = 0xFFFFFFFFu;
        }
    }
    __syncthreads();

    // 256-element parallel Bitonic Sort: descending by s_val, tie-break ascending by s_idx.
    for (uint32_t k = 2u; k <= 256u; k <<= 1u) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1u) {
            uint32_t ixj = tid ^ j;
            if (ixj > tid) {
                float va = s_val[tid], vb = s_val[ixj];
                uint32_t ia = s_idx[tid], ib = s_idx[ixj];
                bool a_better = (va > vb) || (va == vb && ia < ib);
                bool b_better = (vb > va) || (vb == va && ib < ia);
                bool want_desc = ((tid & k) == 0u);
                if ((want_desc && b_better) || (!want_desc && a_better)) {
                    s_val[tid] = vb; s_val[ixj] = va;
                    s_idx[tid] = ib; s_idx[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }

    uint32_t k_lim = (top_k > 0u && top_k < cap) ? top_k : cap;
    bool active = (tid < k_lim) && (s_idx[tid] != 0xFFFFFFFFu);
    float w_exp = active ? expf(s_val[tid] - max_s) : 0.0f;
    float tot_exp = nc_block256_sum(w_exp, s_w);
    float p = (tot_exp > 1e-12f) ? (w_exp / tot_exp) : ((tid == 0u) ? 1.0f : 0.0f);

    // Parallel inclusive prefix-sum for CDF across 256 threads.
    float cdf_w = p;
    #pragma unroll
    for (uint32_t d = 1u; d < 32u; d <<= 1u) {
        float u = __shfl_up_sync(0xFFFFFFFFu, cdf_w, d);
        if (lane >= d) cdf_w += u;
    }
    if (lane == 31u) s_w[wid] = cdf_w;
    __syncthreads();
    if (wid == 0u) {
        float wv = (lane < 8u) ? s_w[lane] : 0.0f;
        float sc = wv;
        #pragma unroll
        for (uint32_t d = 1u; d < 8u; d <<= 1u) {
            float u = __shfl_up_sync(0xFFFFFFFFu, sc, d);
            if (lane >= d) sc += u;
        }
        if (lane < 8u) s_w[lane] = sc - wv;
    }
    __syncthreads();
    float cdf = cdf_w + s_w[wid];
    s_cdf[tid] = cdf;

    // Count active elements and locate top_p cutoff index in parallel.
    uint32_t w_act = static_cast<uint32_t>(__popc(__ballot_sync(0xFFFFFFFFu, active)));
    uint32_t my_cut = (active && top_p < 1.0f && cdf >= top_p) ? (tid + 1u) : 257u;
    #pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        my_cut = min(my_cut, __shfl_xor_sync(0xFFFFFFFFu, my_cut, off));
    }
    if (lane == 0u) {
        s_wi[wid] = w_act;
        s_w[wid] = __uint_as_float(my_cut);
    }
    __syncthreads();
    if (tid == 0u) {
        uint32_t n_act = 0u;
        uint32_t f_cut = 257u;
        for (uint32_t w = 0u; w < 8u; ++w) {
            n_act += s_wi[w];
            f_cut = min(f_cut, __float_as_uint(s_w[w]));
        }
        uint32_t cut = min(n_act, f_cut);
        if (cut == 0u) cut = 1u;
        s_wi[0] = cut;
    }
    __syncthreads();

    uint32_t cut = s_wi[0];
    float renorm = fmaxf(s_cdf[cut - 1u], 1e-12f);
    float inv_r = 1.0f / renorm;
    float p_fin = (tid < cut) ? (p * inv_r) : 0.0f;
    float cdf_fin = (tid < cut) ? (cdf * inv_r) : 2.0f;

    if (tid < cut) {
        out_q_slot[1u + tid] = s_idx[tid];
        out_q_slot[1u + cap + tid] = __float_as_uint(p_fin);
    }

    uint32_t my_pick = (tid < cut && cdf_fin >= uniform_u) ? tid : cut;
    #pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        my_pick = min(my_pick, __shfl_xor_sync(0xFFFFFFFFu, my_pick, off));
    }
    if (lane == 0u) s_wi[wid] = my_pick;
    __syncthreads();
    if (tid == 0u) {
        uint32_t pick = cut;
        for (uint32_t w = 0u; w < 8u; ++w) {
            pick = min(pick, s_wi[w]);
        }
        if (pick >= cut) pick = cut - 1u;
        out_q_slot[0] = cut;
        out_token[0] = s_idx[pick];
    }
}

// ============================================================================
// Wave 8E: Blackwell (`sm_120a` / `sm_121a`) Native `kind::mxf8f6f4` MXFP4 x MXFP8
// Tensor Core Prefill MoE (`W1` + `W2`, `mid8` = 86.6 MB < 128 MB L2, +0 B VRAM!).
// On `sm_80/86/89`, these symbols are omitted and `backend.rs` uses the FP16 `p64` path.
// ============================================================================
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_SPECIFIC__)

__device__ __forceinline__ void nc_e2m1x8_unpack_mxf(uint32_t w8, uint32_t& a_lo, uint32_t& a_hi) {
    uint32_t p0 = __byte_perm(w8, 0u, 0x4140u);
    a_lo = ((p0 & 0x000F000Fu) << 2) | ((p0 & 0x00F000F0u) << 6);
    uint32_t p1 = __byte_perm(w8, 0u, 0x4342u);
    a_hi = ((p1 & 0x000F000Fu) << 2) | ((p1 & 0x00F000F0u) << 6);
}

__device__ __forceinline__ void nc_mma_m16n8k32_e2m1_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sa, uint32_t sb
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}

__device__ __forceinline__ void nc_ue8m0_from_bmax(float bmax, uint8_t& sc_code, float& inv_sc) {
    if (bmax <= 1e-30f) {
        sc_code = 127u;
        inv_sc = 0.0f;
    } else {
        float need = bmax * (1.0f / 448.0f);
        uint32_t bits = __float_as_uint(need);
        uint32_t exp_u = (bits >> 23) & 0xFFu;
        if ((bits & 0x7FFFFFu) != 0u) exp_u += 1u;
        exp_u = min(max(exp_u, 1u), 254u);
        sc_code = static_cast<uint8_t>(exp_u);
        inv_sc = __uint_as_float((254u - exp_u) << 23);
    }
}

__device__ __forceinline__ uint8_t nc_f32_to_e4m3_byte(float v) {
    uint16_t packed;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(packed) : "f"(v), "f"(0.0f));
    return static_cast<uint8_t>(packed & 0xFFu);
}

// Fused `p64` grouping + `z_in (f32) -> MXFP8 (x8 + x_sc)` inside existing `xscratch` buffer (+0 B VRAM!).
// Grid: `(1 + extra_blocks, 1, 1)`, Block: 512 (16 warps; each warp quantizes 32-elem MXFP8 blocks).
extern "C" __global__ void smalltide_nemochonk_moe_group_512_p64_mxf8(
    uint32_t* __restrict__ desc,
    const uint32_t* __restrict__ route,
    const uint32_t* __restrict__ slot_table,
    uint8_t* __restrict__ x_buf,
    const float* __restrict__ z_in,
    uint32_t rows,
    uint32_t hidden,
    uint32_t top_k,
    uint32_t pairs_off_u32,
    uint32_t max_work,
    uint32_t n_launch_work
) {
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint8_t* x8 = x_buf;
    uint8_t* x_sc = x_buf + static_cast<size_t>(rows) * hidden;
    uint32_t n_blk_total = (rows * hidden) >> 5;

    auto quant_blocks = [&](uint32_t b_start, uint32_t b_step) {
        for (uint32_t blk = b_start; blk < n_blk_total; blk += b_step) {
            float v = __ldg(z_in + static_cast<size_t>(blk) * 32u + lane);
            float bmax = fabsf(v);
            #pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, off));
            }
            uint8_t sc_code;
            float inv_sc;
            nc_ue8m0_from_bmax(bmax, sc_code, inv_sc);
            x8[static_cast<size_t>(blk) * 32u + lane] = nc_f32_to_e4m3_byte(v * inv_sc);
            if (lane == 0u) x_sc[blk] = sc_code;
        }
    };

    if (gridDim.x > 1u) {
        if (blockIdx.x > 0u) {
            quant_blocks((blockIdx.x - 1u) * 16u + wid, (gridDim.x - 1u) * 16u);
            return;
        }
    } else {
        quant_blocks(wid, 16u);
    }

    __shared__ uint32_t s_cnt[512];
    __shared__ uint32_t s_cur[512];
    __shared__ uint32_t s_slot[512];
    __shared__ uint32_t s_wsum[16];
    __shared__ uint32_t s_osum[16];
    __shared__ uint32_t s_tot_nw;

    s_cnt[tid] = 0u;
    __syncthreads();

    uint32_t stride_words = 2u * top_k;
    uint32_t total_pairs = rows * top_k;
    for (uint32_t q = tid; q < total_pairs; q += 512u) {
        uint32_t r = q / top_k;
        uint32_t k = q - r * top_k;
        uint32_t e = route[static_cast<size_t>(r) * stride_words + k];
        if (e < 512u) atomicAdd(&s_cnt[e], 1u);
    }
    __syncthreads();

    uint32_t slot = slot_table[tid];
    s_slot[tid] = slot;
    uint32_t c = (slot != 0xFFFFFFFFu) ? s_cnt[tid] : 0u;
    uint32_t nw = (c + 63u) >> 6;

    uint32_t w_inc = nw, o_inc = c;
    #pragma unroll
    for (uint32_t d = 1u; d < 32u; d <<= 1u) {
        uint32_t wu = __shfl_up_sync(0xFFFFFFFFu, w_inc, d);
        uint32_t ou = __shfl_up_sync(0xFFFFFFFFu, o_inc, d);
        if (lane >= d) {
            w_inc += wu;
            o_inc += ou;
        }
    }
    if (lane == 31u) {
        s_wsum[wid] = w_inc;
        s_osum[wid] = o_inc;
    }
    uint32_t wi0 = w_inc - nw;
    uint32_t off = o_inc - c;
    __syncthreads();

    if (wid == 0u) {
        uint32_t wn = (lane < 16u) ? s_wsum[lane] : 0u;
        uint32_t on = (lane < 16u) ? s_osum[lane] : 0u;
        uint32_t w_sc = wn, o_sc = on;
        #pragma unroll
        for (uint32_t d = 1u; d < 16u; d <<= 1u) {
            uint32_t wu = __shfl_up_sync(0xFFFFFFFFu, w_sc, d);
            uint32_t ou = __shfl_up_sync(0xFFFFFFFFu, o_sc, d);
            if (lane >= d) {
                w_sc += wu;
                o_sc += ou;
            }
        }
        if (lane < 16u) {
            s_wsum[lane] = w_sc - wn;
            s_osum[lane] = o_sc - on;
        }
        if (lane == 15u) s_tot_nw = w_sc;
    }
    __syncthreads();

    wi0 += s_wsum[wid];
    off += s_osum[wid];
    s_cur[tid] = off;

    uint32_t* work = desc;
    uint32_t* pairs = desc + pairs_off_u32;

    if (nw > 0u) {
        uint32_t wi = wi0;
        for (uint32_t p = 0u; p < c; p += 64u, ++wi) {
            if (wi < max_work) {
                work[wi * 4u + 0u] = slot;
                work[wi * 4u + 1u] = off + p;
                work[wi * 4u + 2u] = min(64u, c - p);
                work[wi * 4u + 3u] = 0u;
            }
        }
    }
    uint32_t zero_lim = min(n_launch_work, max_work);
    for (uint32_t k = s_tot_nw + tid; k < zero_lim; k += 512u) {
        work[k * 4u + 0u] = 0u;
        work[k * 4u + 1u] = 0u;
        work[k * 4u + 2u] = 0u;
        work[k * 4u + 3u] = 0u;
    }
    __syncthreads();

    for (uint32_t q = tid; q < total_pairs; q += 512u) {
        uint32_t r = q / top_k;
        uint32_t k = q - r * top_k;
        uint32_t e = route[static_cast<size_t>(r) * stride_words + k];
        if (e < 512u && s_slot[e] != 0xFFFFFFFFu) {
            uint32_t pos = atomicAdd(&s_cur[e], 1u);
            pairs[pos] = q;
        }
    }
}

// Shared SMEM for Blackwell `sm_120a` MXFP4 x MXFP8 prefill W1 (`16.75 KiB` total, 0 bank conflicts!).
struct NcMoeW1Mxf8Smem {
    uint32_t xrow[64];            //    256 B
    union {
        struct {
            uint4    x8[2][64][8]; // 16,384 B (double-buffered 64 rows x 128B, XOR-swizzled `c ^ (r & 7)`)
            uint32_t xsc[2][64];   //    512 B (double-buffered 64 rows x 4 UE8M0 scales)
        } k;
        float out[4][16][32];      //  8,192 B (4 warp-pairs x 16 pairs x 32 cols)
    } u;
};

// Blackwell `sm_120a` Native `kind::mxf8f6f4` 64-pair Shared-Input Prefill MXFP4 W1 (`np <= 64`):
// - `Block = 256` (8 warps, `N_TILE = 128`, `grid.y = ceil(inter / 128)`): 2x fewer CTAs and 16x less
//   global `x8` traffic via double-buffered XOR-swizzled SMEM staging (`ZERO` global `x8` loads in inner loop!).
// - 64B full-sector `__ldg(uint4*)` 1-ahead pipelined `W1` loads + exact 4-shuffle 4x4 in-register transpose.
// - Outputs bit-identical contiguous MXFP8 `mid8 + mid_sc` (`86.6 MB < 128 MB L2`) in 32B coalesced bursts.
// Grid: `(n_launch_work, ceil(inter / 128), 1)`, Block: 256 (8 warps).
extern "C" __global__ __launch_bounds__(256, 3) void smalltide_nemochonk_moe_w1_mxfp4_p64_mxf8(
    uint8_t* __restrict__ mid_buf,
    const uint8_t* __restrict__ x_buf,
    const uint8_t* __restrict__ pool,
    const uint32_t* __restrict__ work,
    const uint32_t* __restrict__ pairs,
    uint64_t slab_stride,
    uint64_t x_sc_off,
    uint64_t mid_sc_off,
    uint32_t K,
    uint32_t N,
    uint32_t top_k
) {
    uint32_t wi = blockIdx.x;
    uint32_t np = work[wi * 4u + 2u];
    if (np == 0u) return;
    uint32_t slot = work[wi * 4u + 0u];
    uint32_t p0 = work[wi * 4u + 1u];

    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;

    __shared__ NcMoeW1Mxf8Smem smem;
    if (tid < np) {
        smem.xrow[tid] = __ldg(pairs + p0 + tid) / top_k;
    }
    __syncthreads();

    uint32_t n0_cta = blockIdx.y * 128u;
    uint32_t n0 = n0_cta + wid * 16u;

    const uint8_t* x8 = x_buf;
    const uint8_t* x_sc = x_buf + x_sc_off;
    uint8_t* mid8 = mid_buf;
    uint8_t* mid_sc = mid_buf + mid_sc_off;

    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint8_t* w_base = slab + hdr->w13_weight_offset;
    const uint8_t* s_base = slab + hdr->w13_scale_offset;
    size_t wrow = K >> 1;
    size_t srow = K >> 5;

    uint32_t g = lane >> 2;
    uint32_t t4 = lane & 3u;
    uint32_t nl = n0 + g;
    uint32_t nh = nl + 8u;
    bool blo = nl < N;
    bool bhi = nh < N;
    const uint8_t* w_lo = w_base + static_cast<size_t>(blo ? nl : 0u) * wrow;
    const uint8_t* w_hi = w_base + static_cast<size_t>(bhi ? nh : 0u) * wrow;
    const uint8_t* s_lo = s_base + static_cast<size_t>(blo ? nl : 0u) * srow;
    const uint8_t* s_hi = s_base + static_cast<size_t>(bhi ? nh : 0u) * srow;

    MmaTile16x16 c[4];
    #pragma unroll
    for (uint32_t pt = 0u; pt < 4u; ++pt) c[pt] = mma_zero();

    uint32_t n_blk = K >> 5;
    uint32_t n_blk4 = n_blk & ~3u;
    bool xsc_u32_ok = ((srow & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(x_sc) & 3u) == 0u);
    uint32_t ld_r0 = tid >> 3;
    uint32_t ld_c = tid & 7u;

    auto load_x_chunk4 = [&](uint32_t buf, uint32_t b0) {
        size_t col_off = static_cast<size_t>(b0) << 5;
        if (ld_r0 < np) {
            uint32_t xr = smem.xrow[ld_r0];
            smem.u.k.x8[buf][ld_r0][ld_c ^ (ld_r0 & 7u)] =
                __ldg(reinterpret_cast<const uint4*>(x8 + static_cast<size_t>(xr) * K + col_off) + ld_c);
        }
        uint32_t ld_r1 = ld_r0 + 32u;
        if (ld_r1 < np) {
            uint32_t xr = smem.xrow[ld_r1];
            smem.u.k.x8[buf][ld_r1][ld_c ^ (ld_r1 & 7u)] =
                __ldg(reinterpret_cast<const uint4*>(x8 + static_cast<size_t>(xr) * K + col_off) + ld_c);
        }
        if (tid < np) {
            uint32_t xr = smem.xrow[tid];
            const uint8_t* sp = x_sc + static_cast<size_t>(xr) * srow + b0;
            uint32_t sc4;
            if (xsc_u32_ok) {
                sc4 = __ldg(reinterpret_cast<const uint32_t*>(sp));
            } else {
                sc4 = static_cast<uint32_t>(__ldg(sp + 0u))
                    | (static_cast<uint32_t>(__ldg(sp + 1u)) << 8)
                    | (static_cast<uint32_t>(__ldg(sp + 2u)) << 16)
                    | (static_cast<uint32_t>(__ldg(sp + 3u)) << 24);
            }
            smem.u.k.xsc[buf][tid] = sc4;
        }
    };

    auto run_w1_mxf_smem_blk = [&](uint32_t buf, uint32_t bk, uint32_t wl_pk, uint32_t wh_pk, uint32_t sl_u8, uint32_t sh_u8) {
        uint32_t a0, a1, a2, a3;
        nc_e2m1x8_unpack_mxf(wl_pk, a0, a2);
        nc_e2m1x8_unpack_mxf(wh_pk, a1, a3);
        uint32_t sa = (t4 == 0u) ? sl_u8 : sh_u8;
        uint32_t c0 = bk * 2u;
        uint32_t c1 = c0 + 1u;
        uint32_t sc_shift = bk * 8u;

        #pragma unroll
        for (uint32_t pt = 0u; pt < 4u; ++pt) {
            uint32_t p_base = pt * 16u;
            if (p_base >= np) break;
            uint32_t m_cnt = np - p_base;
            uint32_t r0 = p_base + g;
            bool ok0 = (g < m_cnt);
            uint32_t b0 = 0u, b1 = 0u, sb0 = 127u;
            if (ok0) {
                const uint32_t* p0_u = reinterpret_cast<const uint32_t*>(&smem.u.k.x8[buf][r0][c0 ^ (r0 & 7u)]);
                const uint32_t* p1_u = reinterpret_cast<const uint32_t*>(&smem.u.k.x8[buf][r0][c1 ^ (r0 & 7u)]);
                b0 = p0_u[t4];
                b1 = p1_u[t4];
                sb0 = (smem.u.k.xsc[buf][r0] >> sc_shift) & 0xFFu;
            }
            nc_mma_m16n8k32_e2m1_e4m3(c[pt].v[0], c[pt].v[1], c[pt].v[2], c[pt].v[3], a0, a1, a2, a3, b0, b1, sa, sb0);
            if (m_cnt > 8u) {
                uint32_t r1 = p_base + 8u + g;
                bool ok1 = (8u + g < m_cnt);
                uint32_t b2 = 0u, b3 = 0u, sb1 = 127u;
                if (ok1) {
                    const uint32_t* p2_u = reinterpret_cast<const uint32_t*>(&smem.u.k.x8[buf][r1][c0 ^ (r1 & 7u)]);
                    const uint32_t* p3_u = reinterpret_cast<const uint32_t*>(&smem.u.k.x8[buf][r1][c1 ^ (r1 & 7u)]);
                    b2 = p2_u[t4];
                    b3 = p3_u[t4];
                    sb1 = (smem.u.k.xsc[buf][r1] >> sc_shift) & 0xFFu;
                }
                nc_mma_m16n8k32_e2m1_e4m3(c[pt].v[4], c[pt].v[5], c[pt].v[6], c[pt].v[7], a0, a1, a2, a3, b2, b3, sa, sb1);
            }
        }
    };

    if (n_blk4 > 0u) {
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        load_x_chunk4(0u, 0u);
        uint4 vl = blo ? __ldg(reinterpret_cast<const uint4*>(w_lo + t4 * 16u)) : zero4;
        uint4 vh = bhi ? __ldg(reinterpret_cast<const uint4*>(w_hi + t4 * 16u)) : zero4;
        uint32_t sl4 = blo ? __ldg(reinterpret_cast<const uint32_t*>(s_lo)) : 0u;
        uint32_t sh4 = bhi ? __ldg(reinterpret_cast<const uint32_t*>(s_hi)) : 0u;
        __syncthreads();

        uint32_t cur = 0u;
        for (uint32_t b = 0u; b < n_blk4; b += 4u, cur ^= 1u) {
            uint32_t bn = b + 4u;
            uint4 vl_nxt = zero4, vh_nxt = zero4;
            uint32_t sl4_nxt = 0u, sh4_nxt = 0u;
            if (bn < n_blk4) {
                load_x_chunk4(cur ^ 1u, bn);
                uint32_t woff_n = (bn << 4) + t4 * 16u;
                vl_nxt = blo ? __ldg(reinterpret_cast<const uint4*>(w_lo + woff_n)) : zero4;
                vh_nxt = bhi ? __ldg(reinterpret_cast<const uint4*>(w_hi + woff_n)) : zero4;
                sl4_nxt = blo ? __ldg(reinterpret_cast<const uint32_t*>(s_lo + bn)) : 0u;
                sh4_nxt = bhi ? __ldg(reinterpret_cast<const uint32_t*>(s_hi + bn)) : 0u;
            }

            if (n0 < N) {
                uint32_t wl0, wl1, wl2, wl3, wh0, wh1, wh2, wh3;
                nc_transpose_4x4_u32(
                    __byte_perm(vl.x, vl.z, 0x5410u),
                    __byte_perm(vl.x, vl.z, 0x7632u),
                    __byte_perm(vl.y, vl.w, 0x5410u),
                    __byte_perm(vl.y, vl.w, 0x7632u),
                    t4, wl0, wl1, wl2, wl3
                );
                nc_transpose_4x4_u32(
                    __byte_perm(vh.x, vh.z, 0x5410u),
                    __byte_perm(vh.x, vh.z, 0x7632u),
                    __byte_perm(vh.y, vh.w, 0x5410u),
                    __byte_perm(vh.y, vh.w, 0x7632u),
                    t4, wh0, wh1, wh2, wh3
                );

                run_w1_mxf_smem_blk(cur, 0u, wl0, wh0, sl4 & 0xFFu, sh4 & 0xFFu);
                run_w1_mxf_smem_blk(cur, 1u, wl1, wh1, (sl4 >> 8) & 0xFFu, (sh4 >> 8) & 0xFFu);
                run_w1_mxf_smem_blk(cur, 2u, wl2, wh2, (sl4 >> 16) & 0xFFu, (sh4 >> 16) & 0xFFu);
                run_w1_mxf_smem_blk(cur, 3u, wl3, wh3, sl4 >> 24, sh4 >> 24);
            }

            vl = vl_nxt; vh = vh_nxt; sl4 = sl4_nxt; sh4 = sh4_nxt;
            if (bn < n_blk4) __syncthreads();
        }
    }
    if (n0 < N && n_blk4 < n_blk) {
        for (uint32_t b = n_blk4; b < n_blk; ++b) {
            uint32_t off_lo = (b << 4) + t4 * 2u;
            uint32_t wl0 = blo ? static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(w_lo + off_lo))) : 0u;
            uint32_t wl1 = blo ? static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(w_lo + off_lo + 8u))) : 0u;
            uint32_t wh0 = bhi ? static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(w_hi + off_lo))) : 0u;
            uint32_t wh1 = bhi ? static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(w_hi + off_lo + 8u))) : 0u;
            uint32_t sl_u8 = blo ? static_cast<uint32_t>(__ldg(s_lo + b)) : 127u;
            uint32_t sh_u8 = bhi ? static_cast<uint32_t>(__ldg(s_hi + b)) : 127u;
            uint32_t a0, a1, a2, a3;
            nc_e2m1x8_unpack_mxf(wl0 | (wl1 << 16), a0, a2);
            nc_e2m1x8_unpack_mxf(wh0 | (wh1 << 16), a1, a3);
            uint32_t sa = (t4 == 0u) ? sl_u8 : sh_u8;
            uint32_t xoff = (b << 5) + t4 * 4u;
            #pragma unroll
            for (uint32_t pt = 0u; pt < 4u; ++pt) {
                uint32_t p_base = pt * 16u;
                if (p_base >= np) break;
                uint32_t m_cnt = np - p_base;
                bool ok0 = g < m_cnt;
                uint32_t xr0 = ok0 ? smem.xrow[p_base + g] : 0u;
                uint32_t b0 = ok0 ? __ldg(reinterpret_cast<const uint32_t*>(x8 + static_cast<size_t>(xr0) * K + xoff)) : 0u;
                uint32_t b1 = ok0 ? __ldg(reinterpret_cast<const uint32_t*>(x8 + static_cast<size_t>(xr0) * K + xoff + 16u)) : 0u;
                uint32_t sb0 = ok0 ? static_cast<uint32_t>(__ldg(x_sc + static_cast<size_t>(xr0) * srow + b)) : 127u;
                nc_mma_m16n8k32_e2m1_e4m3(c[pt].v[0], c[pt].v[1], c[pt].v[2], c[pt].v[3], a0, a1, a2, a3, b0, b1, sa, sb0);
                if (m_cnt > 8u) {
                    bool ok1 = (8u + g) < m_cnt;
                    uint32_t xr1 = ok1 ? smem.xrow[p_base + 8u + g] : 0u;
                    uint32_t b2 = ok1 ? __ldg(reinterpret_cast<const uint32_t*>(x8 + static_cast<size_t>(xr1) * K + xoff)) : 0u;
                    uint32_t b3 = ok1 ? __ldg(reinterpret_cast<const uint32_t*>(x8 + static_cast<size_t>(xr1) * K + xoff + 16u)) : 0u;
                    uint32_t sb1 = ok1 ? static_cast<uint32_t>(__ldg(x_sc + static_cast<size_t>(xr1) * srow + b)) : 127u;
                    nc_mma_m16n8k32_e2m1_e4m3(c[pt].v[4], c[pt].v[5], c[pt].v[6], c[pt].v[7], a0, a1, a2, a3, b2, b3, sa, sb1);
                }
            }
        }
    }
    __syncthreads(); // Ensure all warps finish reading `smem.u.k` before reusing union for `smem.u.out`!

    // Epilogue: stage ClampedReLU^2 into `smem.u.out[wp][16][32]` and quantize 32-col MXFP8 blocks in warp registers!
    uint32_t wp = wid >> 1;          // 0..3 (which 32-col block of the 128-col CTA)
    uint32_t sub_w = wid & 1u;       // 0 or 1 (which 16-col half within the 32-col block)
    uint32_t c_off = sub_w * 16u;
    uint32_t cm0 = t4 * 2u, cm1 = cm0 + 1u, cm2 = 8u + cm0, cm3 = cm2 + 1u;
    uint32_t n_blk_col = n0_cta + wp * 32u;
    uint32_t n_sc_stride = N >> 5;
    uint32_t sc_col = n_blk_col >> 5;

    #pragma unroll
    for (uint32_t pt = 0u; pt < 4u; ++pt) {
        uint32_t p_base = pt * 16u;
        if (p_base >= np) break;
        uint32_t m_cnt = min(16u, np - p_base);
        smem.u.out[wp][cm0][c_off + g]      = nc_clamped_relu2(c[pt].v[0], 16.0f);
        smem.u.out[wp][cm1][c_off + g]      = nc_clamped_relu2(c[pt].v[1], 16.0f);
        smem.u.out[wp][cm0][c_off + g + 8u] = nc_clamped_relu2(c[pt].v[2], 16.0f);
        smem.u.out[wp][cm1][c_off + g + 8u] = nc_clamped_relu2(c[pt].v[3], 16.0f);
        smem.u.out[wp][cm2][c_off + g]      = nc_clamped_relu2(c[pt].v[4], 16.0f);
        smem.u.out[wp][cm3][c_off + g]      = nc_clamped_relu2(c[pt].v[5], 16.0f);
        smem.u.out[wp][cm2][c_off + g + 8u] = nc_clamped_relu2(c[pt].v[6], 16.0f);
        smem.u.out[wp][cm3][c_off + g + 8u] = nc_clamped_relu2(c[pt].v[7], 16.0f);
        __syncthreads();

        if (n_blk_col < N) {
            for (uint32_t mr = sub_w; mr < m_cnt; mr += 2u) {
                float v = smem.u.out[wp][mr][lane];
                float bmax = v; // ClampedReLU^2 >= 0!
                #pragma unroll
                for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                    bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, off));
                }
                uint8_t sc_code;
                float inv_sc;
                nc_ue8m0_from_bmax(bmax, sc_code, inv_sc);
                uint32_t dst_row = p0 + p_base + mr;
                mid8[static_cast<size_t>(dst_row) * N + n_blk_col + lane] = nc_f32_to_e4m3_byte(v * inv_sc);
                if (lane == 0u) {
                    mid_sc[static_cast<size_t>(dst_row) * n_sc_stride + sc_col] = sc_code;
                }
            }
        }
        __syncthreads();
    }
}

// Shared SMEM for Blackwell `sm_120a` MXFP4 x MXFP8 prefill W2 (`11.8 KiB` total, 0 bank conflicts!).
struct NcMoeW2Mxf8Smem {
    uint32_t pairs[64];       //   256 B
    uint32_t mid8[64][12];    // 3,072 B (16B aligned, stride 12 words = 0 bank conflicts!)
    uint8_t  mid_sc[64];      //    64 B
    uint8_t  s2[256];         //   256 B
    uint32_t w2_t[8][264];    // 8,448 B (swizzled `col ^ ((col >> 5) & 7)` = 0 bank conflicts on store & load!)
};

__device__ __forceinline__ uint32_t nc_w2_swz(uint32_t col) {
    return col ^ ((col >> 5) & 7u);
}

// Blackwell `sm_120a` Native `kind::mxf8f6f4` `v1` neuron-major W2 (`1 <= np <= 64`, `N_TILE = 256`, `Block = 256`):
// - `mid8` is `86.6 MB < 128 MB L2` (100% L2 hit across `grid.y = 3`!).
// - `w2` loaded as 128B full-line `st_ld_noalloc_u32` (32 threads x 4B per K-row), transposed in-register
//   into bank-conflict-free `w2_t[8][264]` (`8.25 KiB`), overlapped 1-ahead with `m16n8k32` MMAs!
// - Zero `t0/t1` temp accumulators, zero `decode_ue8m0`, zero `fmaf` scaling, coalesced `float4` epilogue!
__device__ __forceinline__ void nc_moe_w2_neuron_major_mxf8_p64(
    float* __restrict__ tmp,
    const uint8_t* __restrict__ mid8,
    const uint8_t* __restrict__ mid_sc,
    const uint8_t* __restrict__ slab,
    const ExpertSlabHeaderGpu* __restrict__ hdr,
    const uint32_t* __restrict__ exp_pairs,
    uint32_t p0,
    uint32_t np,
    uint32_t hidden,
    uint32_t inter,
    NcMoeW2Mxf8Smem& smem
) {
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t g = lane >> 2;
    uint32_t t4 = lane & 3u;

    if (tid < np) smem.pairs[tid] = __ldg(exp_pairs + tid);
    __syncthreads();

    const uint8_t* w2_base = slab + hdr->w2_weight_offset;
    const uint8_t* s2_base = slab + hdr->w2_scale_offset;
    const size_t w2_k_stride = static_cast<size_t>(hidden >> 1);
    const size_t s2_g_stride = static_cast<size_t>(hidden);
    const size_t sc_row_stride = static_cast<size_t>(inter >> 5);

    const uint32_t tile_col0 = blockIdx.y * 256u;

    // 256 threads = 8 k-groups (4 K-rows each = 32 K-rows) x 32 col-groups (8 cols each = 256 cols).
    const uint32_t k_grp = wid;        // 0..7 -> K-rows [k_grp*4 .. k_grp*4+3]
    const uint32_t c8 = lane;          // 0..31 -> cols [c8*8 .. c8*8+7] (32 lanes x 4B = 128B full line!)
    const bool c8_ok = (tile_col0 + c8 * 8u) < hidden;
    const size_t w2_c_off = static_cast<size_t>((tile_col0 + c8 * 8u) >> 1);
    const bool s2_ok = (tile_col0 + tid) < hidden;

    // `tid < 128`: loads `mid8[0..np-1]` (64 pairs x 32 bytes = 2048 B = 128 x uint4!).
    const uint32_t p_loc = tid >> 1;   // 0..63
    const uint32_t k16 = tid & 1u;     // 0 or 1 -> 16 bytes = 4 uint32s
    const bool mid_ok = (tid < 128u && p_loc < np);
    const uint8_t* mid_ptr = mid_ok ? (mid8 + static_cast<size_t>(p0 + p_loc) * inter + k16 * 16u) : nullptr;
    const bool msc_ok = (tid < np);
    const uint8_t* msc_ptr = msc_ok ? (mid_sc + static_cast<size_t>(p0 + tid) * sc_row_stride) : nullptr;

    const bool big_np = (np > 32u);
    const uint32_t half_id = big_np ? (wid >> 2) : 0u;
    const uint32_t cg = big_np ? (wid & 3u) : wid;
    const uint32_t warp_col_base = big_np ? (cg * 64u) : (cg * 32u);
    const uint32_t n_ct = big_np ? 4u : 2u;
    const uint32_t p_base = half_id * 32u;
    const uint32_t m_cnt = big_np ? ((half_id == 0u) ? 32u : (np - 32u)) : np;
    const bool has_hi0 = (m_cnt > 8u);
    const bool has_p1 = (m_cnt > 16u);
    const bool has_hi1 = (m_cnt > 24u);

    MmaTile16x16 c0[4], c1[4];
    #pragma unroll
    for (uint32_t ct = 0u; ct < 4u; ++ct) {
        c0[ct] = mma_zero();
        c1[ct] = mma_zero();
    }

    auto load_w2_4 = [&](uint32_t gb, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
        if (c8_ok) {
            size_t k0 = static_cast<size_t>((gb << 5) + k_grp * 4u);
            r0 = st_ld_noalloc_u32(reinterpret_cast<const uint32_t*>(w2_base + (k0 + 0u) * w2_k_stride + w2_c_off));
            r1 = st_ld_noalloc_u32(reinterpret_cast<const uint32_t*>(w2_base + (k0 + 1u) * w2_k_stride + w2_c_off));
            r2 = st_ld_noalloc_u32(reinterpret_cast<const uint32_t*>(w2_base + (k0 + 2u) * w2_k_stride + w2_c_off));
            r3 = st_ld_noalloc_u32(reinterpret_cast<const uint32_t*>(w2_base + (k0 + 3u) * w2_k_stride + w2_c_off));
        } else {
            r0 = r1 = r2 = r3 = 0u;
        }
    };

    const uint32_t n_blk = inter >> 5;
    if (n_blk > 0u) {
        uint4 mid_v = mid_ok ? __ldg(reinterpret_cast<const uint4*>(mid_ptr)) : make_uint4(0u, 0u, 0u, 0u);
        uint8_t msc_v = msc_ok ? __ldg(msc_ptr) : 127u;
        uint8_t s2_v = s2_ok ? __ldg(s2_base + tile_col0 + tid) : 127u;
        uint32_t r0, r1, r2, r3;
        load_w2_4(0u, r0, r1, r2, r3);

        for (uint32_t gb = 0u; gb < n_blk; ++gb) {
            if (tid < 128u) {
                *reinterpret_cast<uint4*>(&smem.mid8[p_loc][k16 * 4u]) = mid_v;
            }
            if (tid < 64u) smem.mid_sc[tid] = msc_v;
            smem.s2[tid] = s2_v;

            // In-register 4x8 transpose + nibble << 2 unpack straight into bank-conflict-free `smem.w2_t[k_grp][swz]`!
            uint32_t p01_01 = __byte_perm(r0, r1, 0x5140u);
            uint32_t p23_01 = __byte_perm(r2, r3, 0x5140u);
            uint32_t u0 = __byte_perm(p01_01, p23_01, 0x5410u);
            uint32_t u1 = __byte_perm(p01_01, p23_01, 0x7632u);
            uint32_t p01_23 = __byte_perm(r0, r1, 0x7362u);
            uint32_t p23_23 = __byte_perm(r2, r3, 0x7362u);
            uint32_t u2 = __byte_perm(p01_23, p23_23, 0x5410u);
            uint32_t u3 = __byte_perm(p01_23, p23_23, 0x7632u);

            uint32_t cb = c8 * 8u;
            smem.w2_t[k_grp][nc_w2_swz(cb + 0u)] = (u0 & 0x0F0F0F0Fu) << 2;
            smem.w2_t[k_grp][nc_w2_swz(cb + 1u)] = (u0 & 0xF0F0F0F0u) >> 2;
            smem.w2_t[k_grp][nc_w2_swz(cb + 2u)] = (u1 & 0x0F0F0F0Fu) << 2;
            smem.w2_t[k_grp][nc_w2_swz(cb + 3u)] = (u1 & 0xF0F0F0F0u) >> 2;
            smem.w2_t[k_grp][nc_w2_swz(cb + 4u)] = (u2 & 0x0F0F0F0Fu) << 2;
            smem.w2_t[k_grp][nc_w2_swz(cb + 5u)] = (u2 & 0xF0F0F0F0u) >> 2;
            smem.w2_t[k_grp][nc_w2_swz(cb + 6u)] = (u3 & 0x0F0F0F0Fu) << 2;
            smem.w2_t[k_grp][nc_w2_swz(cb + 7u)] = (u3 & 0xF0F0F0F0u) >> 2;
            __syncthreads();

            // 1-ahead prefetch of `mid8`, `mid_sc`, `s2`, and `w2` for `gb + 1` overlapping all MMAs!
            uint32_t gbn = gb + 1u;
            uint4 mid_nxt = make_uint4(0u, 0u, 0u, 0u);
            uint8_t msc_nxt = 127u;
            uint8_t s2_nxt = 127u;
            uint32_t r0n = 0u, r1n = 0u, r2n = 0u, r3n = 0u;
            if (gbn < n_blk) {
                if (mid_ok) mid_nxt = __ldg(reinterpret_cast<const uint4*>(mid_ptr + (gbn << 5)));
                if (msc_ok) msc_nxt = __ldg(msc_ptr + gbn);
                if (s2_ok) s2_nxt = __ldg(s2_base + static_cast<size_t>(gbn) * s2_g_stride + tile_col0 + tid);
                load_w2_4(gbn, r0n, r1n, r2n, r3n);
            }

            // Preload `mid8` B-fragments once and reuse across all `ct` col-tiles!
            uint32_t b00 = smem.mid8[p_base + g][t4];
            uint32_t b01 = smem.mid8[p_base + g][4u + t4];
            uint32_t sb0 = static_cast<uint32_t>(smem.mid_sc[p_base + g]);
            uint32_t b10 = 0u, b11 = 0u, sb1 = 127u;
            if (has_hi0) {
                b10 = smem.mid8[p_base + 8u + g][t4];
                b11 = smem.mid8[p_base + 8u + g][4u + t4];
                sb1 = static_cast<uint32_t>(smem.mid_sc[p_base + 8u + g]);
            }
            uint32_t b20 = 0u, b21 = 0u, sb2 = 127u;
            uint32_t b30 = 0u, b31 = 0u, sb3 = 127u;
            if (has_p1) {
                b20 = smem.mid8[p_base + 16u + g][t4];
                b21 = smem.mid8[p_base + 16u + g][4u + t4];
                sb2 = static_cast<uint32_t>(smem.mid_sc[p_base + 16u + g]);
                if (has_hi1) {
                    b30 = smem.mid8[p_base + 24u + g][t4];
                    b31 = smem.mid8[p_base + 24u + g][4u + t4];
                    sb3 = static_cast<uint32_t>(smem.mid_sc[p_base + 24u + g]);
                }
            }

            #pragma unroll
            for (uint32_t ct = 0u; ct < 4u; ++ct) {
                if (ct >= n_ct) break;
                uint32_t col_w = warp_col_base + ct * 16u;
                if (tile_col0 + col_w >= hidden) continue;
                uint32_t sl_c = nc_w2_swz(col_w + g);
                uint32_t sh_c = nc_w2_swz(col_w + 8u + g);
                uint32_t a0 = smem.w2_t[t4][sl_c];
                uint32_t a2 = smem.w2_t[4u + t4][sl_c];
                uint32_t a1 = smem.w2_t[t4][sh_c];
                uint32_t a3 = smem.w2_t[4u + t4][sh_c];
                uint32_t sa = (t4 == 0u) ? static_cast<uint32_t>(smem.s2[col_w + g]) : static_cast<uint32_t>(smem.s2[col_w + 8u + g]);

                nc_mma_m16n8k32_e2m1_e4m3(c0[ct].v[0], c0[ct].v[1], c0[ct].v[2], c0[ct].v[3], a0, a1, a2, a3, b00, b01, sa, sb0);
                if (has_hi0) {
                    nc_mma_m16n8k32_e2m1_e4m3(c0[ct].v[4], c0[ct].v[5], c0[ct].v[6], c0[ct].v[7], a0, a1, a2, a3, b10, b11, sa, sb1);
                }
                if (has_p1) {
                    nc_mma_m16n8k32_e2m1_e4m3(c1[ct].v[0], c1[ct].v[1], c1[ct].v[2], c1[ct].v[3], a0, a1, a2, a3, b20, b21, sa, sb2);
                    if (has_hi1) {
                        nc_mma_m16n8k32_e2m1_e4m3(c1[ct].v[4], c1[ct].v[5], c1[ct].v[6], c1[ct].v[7], a0, a1, a2, a3, b30, b31, sa, sb3);
                    }
                }
            }
            __syncthreads();
            mid_v = mid_nxt; msc_v = msc_nxt; s2_v = s2_nxt;
            r0 = r0n; r1 = r1n; r2 = r2n; r3 = r3n;
        }
    }

    // Coalesced float4 epilogue staged through `smem.w2_t` (`8,448 B >= 8*16*16*4 = 8,192 B`, 0 extra SMEM!).
    float (*s_out)[16][16] = reinterpret_cast<float (*)[16][16]>(&smem.w2_t[0][0]);
    uint32_t cm0 = t4 * 2u, cm1 = cm0 + 1u, cm2 = 8u + cm0, cm3 = cm2 + 1u;
    uint32_t r_sub = lane >> 2;
    uint32_t c4 = (lane & 3u) * 4u;
    auto flush_16 = [&](const MmaTile16x16& tile, uint32_t p_off_local, uint32_t cnt_16, uint32_t dst_col) {
        s_out[wid][cm0][g]      = tile.v[0]; s_out[wid][cm1][g]      = tile.v[1];
        s_out[wid][cm0][g + 8u] = tile.v[2]; s_out[wid][cm1][g + 8u] = tile.v[3];
        s_out[wid][cm2][g]      = tile.v[4]; s_out[wid][cm3][g]      = tile.v[5];
        s_out[wid][cm2][g + 8u] = tile.v[6]; s_out[wid][cm3][g + 8u] = tile.v[7];
        __syncwarp();
        for (uint32_t r0 = 0u; r0 < cnt_16; r0 += 8u) {
            uint32_t mr = r0 + r_sub;
            if (mr < cnt_16) {
                *reinterpret_cast<float4*>(tmp + static_cast<size_t>(smem.pairs[p_off_local + mr]) * hidden + dst_col) =
                    *reinterpret_cast<const float4*>(&s_out[wid][mr][c4]);
            }
        }
        __syncwarp();
    };
    #pragma unroll
    for (uint32_t ct = 0u; ct < 4u; ++ct) {
        if (ct >= n_ct) break;
        uint32_t col_w = warp_col_base + ct * 16u;
        if (tile_col0 + col_w >= hidden) continue;
        uint32_t dst_col = tile_col0 + col_w + c4;
        flush_16(c0[ct], p_base, min(16u, m_cnt), dst_col);
        if (has_p1) {
            flush_16(c1[ct], p_base + 16u, m_cnt - 16u, dst_col);
        }
    }
}

// Row-major (`v0`) counterpart of `w2_mxfp4_p64_mxf8` (bit-exact parity with `v1`!).
__device__ __forceinline__ void nc_moe_w2_row_major_mxf8_p64(
    float* __restrict__ tmp,
    const uint8_t* __restrict__ mid8,
    const uint8_t* __restrict__ mid_sc,
    const uint8_t* __restrict__ slab,
    const ExpertSlabHeaderGpu* __restrict__ hdr,
    const uint32_t* __restrict__ exp_pairs,
    uint32_t p0,
    uint32_t np,
    uint32_t hidden,
    uint32_t inter,
    NcMoeW2Mxf8Smem& smem
) {
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t g = lane >> 2;
    uint32_t t4 = lane & 3u;

    if (tid < np) smem.pairs[tid] = __ldg(exp_pairs + tid);
    __syncthreads();

    const uint8_t* w_base = slab + hdr->w2_weight_offset;
    const uint8_t* s_base = slab + hdr->w2_scale_offset;
    size_t wrow = inter >> 1;
    size_t srow = inter >> 5;
    uint32_t tile_col0 = blockIdx.y * 256u;
    uint32_t n_blk = inter >> 5;

    for (uint32_t ct = 0u; ct < 2u; ++ct) {
        uint32_t n0 = tile_col0 + wid * 32u + ct * 16u;
        if (n0 >= hidden) continue;
        uint32_t nl = n0 + g;
        uint32_t nh = nl + 8u;
        bool blo = nl < hidden;
        bool bhi = nh < hidden;
        const uint8_t* w_lo = w_base + static_cast<size_t>(blo ? nl : 0u) * wrow;
        const uint8_t* w_hi = w_base + static_cast<size_t>(bhi ? nh : 0u) * wrow;
        const uint8_t* s_lo = s_base + static_cast<size_t>(blo ? nl : 0u) * srow;
        const uint8_t* s_hi = s_base + static_cast<size_t>(bhi ? nh : 0u) * srow;

        MmaTile16x16 c[4];
        #pragma unroll
        for (uint32_t pt = 0u; pt < 4u; ++pt) c[pt] = mma_zero();

        for (uint32_t b = 0u; b < n_blk; ++b) {
            uint32_t off_lo = (b << 4) + t4 * 2u;
            uint32_t wl0 = blo ? static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(w_lo + off_lo))) : 0u;
            uint32_t wl1 = blo ? static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(w_lo + off_lo + 8u))) : 0u;
            uint32_t wh0 = bhi ? static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(w_hi + off_lo))) : 0u;
            uint32_t wh1 = bhi ? static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(w_hi + off_lo + 8u))) : 0u;
            uint32_t a0, a1, a2, a3;
            nc_e2m1x8_unpack_mxf(wl0 | (wl1 << 16), a0, a2);
            nc_e2m1x8_unpack_mxf(wh0 | (wh1 << 16), a1, a3);
            uint32_t sa = (t4 == 0u) ? (blo ? static_cast<uint32_t>(__ldg(s_lo + b)) : 127u)
                                     : (bhi ? static_cast<uint32_t>(__ldg(s_hi + b)) : 127u);
            uint32_t moff = (b << 5) + t4 * 4u;
            #pragma unroll
            for (uint32_t pt = 0u; pt < 4u; ++pt) {
                uint32_t p_base = pt * 16u;
                if (p_base >= np) break;
                uint32_t m_cnt = np - p_base;
                bool ok0 = g < m_cnt;
                uint32_t mr0 = p0 + p_base + g;
                uint32_t b0 = ok0 ? __ldg(reinterpret_cast<const uint32_t*>(mid8 + static_cast<size_t>(mr0) * inter + moff)) : 0u;
                uint32_t b1 = ok0 ? __ldg(reinterpret_cast<const uint32_t*>(mid8 + static_cast<size_t>(mr0) * inter + moff + 16u)) : 0u;
                uint32_t sb0 = ok0 ? static_cast<uint32_t>(__ldg(mid_sc + static_cast<size_t>(mr0) * srow + b)) : 127u;
                nc_mma_m16n8k32_e2m1_e4m3(c[pt].v[0], c[pt].v[1], c[pt].v[2], c[pt].v[3], a0, a1, a2, a3, b0, b1, sa, sb0);
                if (m_cnt > 8u) {
                    bool ok1 = (8u + g) < m_cnt;
                    uint32_t mr1 = p0 + p_base + 8u + g;
                    uint32_t b2 = ok1 ? __ldg(reinterpret_cast<const uint32_t*>(mid8 + static_cast<size_t>(mr1) * inter + moff)) : 0u;
                    uint32_t b3 = ok1 ? __ldg(reinterpret_cast<const uint32_t*>(mid8 + static_cast<size_t>(mr1) * inter + moff + 16u)) : 0u;
                    uint32_t sb1 = ok1 ? static_cast<uint32_t>(__ldg(mid_sc + static_cast<size_t>(mr1) * srow + b)) : 127u;
                    nc_mma_m16n8k32_e2m1_e4m3(c[pt].v[4], c[pt].v[5], c[pt].v[6], c[pt].v[7], a0, a1, a2, a3, b2, b3, sa, sb1);
                }
            }
        }

        uint32_t cm0 = t4 * 2u, cm1 = cm0 + 1u, cm2 = 8u + cm0, cm3 = cm2 + 1u;
        #pragma unroll
        for (uint32_t pt = 0u; pt < 4u; ++pt) {
            uint32_t p_base = pt * 16u;
            if (p_base >= np) break;
            if (blo) {
                if (p_base + cm0 < np) tmp[static_cast<size_t>(smem.pairs[p_base + cm0]) * hidden + nl] = c[pt].v[0];
                if (p_base + cm1 < np) tmp[static_cast<size_t>(smem.pairs[p_base + cm1]) * hidden + nl] = c[pt].v[1];
                if (p_base + cm2 < np) tmp[static_cast<size_t>(smem.pairs[p_base + cm2]) * hidden + nl] = c[pt].v[4];
                if (p_base + cm3 < np) tmp[static_cast<size_t>(smem.pairs[p_base + cm3]) * hidden + nl] = c[pt].v[5];
            }
            if (bhi) {
                if (p_base + cm0 < np) tmp[static_cast<size_t>(smem.pairs[p_base + cm0]) * hidden + nh] = c[pt].v[2];
                if (p_base + cm1 < np) tmp[static_cast<size_t>(smem.pairs[p_base + cm1]) * hidden + nh] = c[pt].v[3];
                if (p_base + cm2 < np) tmp[static_cast<size_t>(smem.pairs[p_base + cm2]) * hidden + nh] = c[pt].v[6];
                if (p_base + cm3 < np) tmp[static_cast<size_t>(smem.pairs[p_base + cm3]) * hidden + nh] = c[pt].v[7];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_nemochonk_moe_w2_mxfp4_p64_mxf8(
    float* __restrict__ tmp,
    const uint8_t* __restrict__ mid_buf,
    const uint8_t* __restrict__ pool,
    const uint32_t* __restrict__ work,
    const uint32_t* __restrict__ pairs,
    uint64_t slab_stride,
    uint64_t mid_sc_off,
    uint32_t hidden,
    uint32_t inter,
    uint32_t top_k
) {
    __shared__ NcMoeW2Mxf8Smem mxf_smem;
    uint32_t wi = blockIdx.x;
    uint32_t np = work[wi * 4u + 2u];
    if (np == 0u) return;
    uint32_t slot = work[wi * 4u + 0u];
    uint32_t p0 = work[wi * 4u + 1u];
    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint8_t* mid8 = mid_buf;
    const uint8_t* mid_sc = mid_buf + mid_sc_off;
    if (hdr->_reserved[0] == 1u) {
        nc_moe_w2_neuron_major_mxf8_p64(tmp, mid8, mid_sc, slab, hdr, pairs + p0, p0, np, hidden, inter, mxf_smem);
    } else {
        nc_moe_w2_row_major_mxf8_p64(tmp, mid8, mid_sc, slab, hdr, pairs + p0, p0, np, hidden, inter, mxf_smem);
    }
}

#endif // sm_120a / sm_121a native kind::mxf8f6f4 MoE
