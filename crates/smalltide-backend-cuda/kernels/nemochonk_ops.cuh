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

__device__ __forceinline__ void nc_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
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
// 1. 3-Stream Wide Residual (templated over FP32 / BF16 `streams`)
// ---------------------------------------------------------------------------

template <bool STREAMS_BF16>
struct NcStreamTraits;

template <>
struct NcStreamTraits<false> {
    using Scalar = float;
    using Vec4 = float4;
    static __device__ __forceinline__ float load1(const float* p, uint32_t i) { return p[i]; }
    static __device__ __forceinline__ void store1(float* p, uint32_t i, float v) { p[i] = v; }
    static __device__ __forceinline__ float4 load4(const float4* p, uint32_t i) { return p[i]; }
    static __device__ __forceinline__ float4 ldg4(const float4* p, uint32_t i) { return __ldg(p + i); }
    static __device__ __forceinline__ void store4(float4* p, uint32_t i, float4 v) { p[i] = v; }
};

template <>
struct NcStreamTraits<true> {
    using Scalar = uint16_t;
    using Vec4 = uint2;
    static __device__ __forceinline__ float load1(const uint16_t* p, uint32_t i) {
        return __uint_as_float(static_cast<uint32_t>(p[i]) << 16);
    }
    static __device__ __forceinline__ void store1(uint16_t* p, uint32_t i, float v) {
        p[i] = f32_to_bf16_rne(v);
    }
    static __device__ __forceinline__ float4 load4(const uint2* p, uint32_t i) {
        return decode_bf16x4(p[i]);
    }
    static __device__ __forceinline__ float4 ldg4(const uint2* p, uint32_t i) {
        return decode_bf16x4(__ldg(p + i));
    }
    static __device__ __forceinline__ void store4(uint2* p, uint32_t i, float4 v) {
        p[i] = make_uint2(pack_bf16x2_rne(v.x, v.y), pack_bf16x2_rne(v.z, v.w));
    }
};

// Expands `[rows, H]` f32 -> `[rows, hc_count, H]` BF16 by repeating each token embedding.
// Grid: ((H/4 + 255)/256, rows, 1), Block: 256.
extern "C" __global__ void smalltide_nemochonk_repeat_hc_bf16(
    uint16_t* __restrict__ out_bf16,
    const float* __restrict__ emb,
    uint32_t rows,
    uint32_t hc_count,
    uint32_t hidden
) {
    uint32_t d4 = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t r = blockIdx.y;
    uint32_t h4 = hidden >> 2;
    if (r >= rows || d4 >= h4) return;
    float4 v = reinterpret_cast<const float4*>(emb + static_cast<size_t>(r) * hidden)[d4];
    uint2 b = make_uint2(pack_bf16x2_rne(v.x, v.y), pack_bf16x2_rne(v.z, v.w));
    uint2* dst = reinterpret_cast<uint2*>(out_bf16 + static_cast<size_t>(r) * hc_count * hidden);
    for (uint32_t s = 0u; s < hc_count; ++s) {
        dst[static_cast<size_t>(s) * h4 + d4] = b;
    }
}

// Grid: (rows, 1, 1), Block: 256.
// Reads `streams [rows, 3, hidden]`, mixes with `alpha[0..2]`, and optionally applies 1-centered RMSNorm.
template <bool STREAMS_BF16>
__device__ __forceinline__ void nc_wide_read_rmsnorm_impl(
    float* __restrict__ out,
    const typename NcStreamTraits<STREAMS_BF16>::Scalar* __restrict__ streams,
    float a0,
    float a1,
    float a2,
    const float* __restrict__ norm_w,
    uint32_t rows,
    uint32_t hidden,
    float eps
) {
    using T = NcStreamTraits<STREAMS_BF16>;
    using Scalar = typename T::Scalar;
    using Vec4 = typename T::Vec4;

    uint32_t r = blockIdx.x;
    if (r >= rows) return;
    uint32_t tid = threadIdx.x;

    const Scalar* s0 = streams + static_cast<size_t>(r) * 3u * hidden;
    const Scalar* s1 = s0 + hidden;
    const Scalar* s2 = s1 + hidden;
    float* dst = out + static_cast<size_t>(r) * hidden;
    st_pdl_wait();

    bool aligned4 = ((hidden & 3u) == 0u)
        && ((reinterpret_cast<uintptr_t>(streams) & (sizeof(Vec4) - 1u)) == 0u)
        && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u)
        && (norm_w == nullptr || (reinterpret_cast<uintptr_t>(norm_w) & 15u) == 0u);

    if (norm_w == nullptr) {
        if (aligned4) {
            uint32_t h4 = hidden >> 2;
            const Vec4* p0 = reinterpret_cast<const Vec4*>(s0);
            const Vec4* p1 = reinterpret_cast<const Vec4*>(s1);
            const Vec4* p2 = reinterpret_cast<const Vec4*>(s2);
            float4* po = reinterpret_cast<float4*>(dst);
            for (uint32_t i = tid; i < h4; i += blockDim.x) {
                float4 x0 = T::ldg4(p0, i);
                float4 x1 = T::ldg4(p1, i);
                float4 x2 = T::ldg4(p2, i);
                po[i] = make_float4(
                    fmaf(a0, x0.x, fmaf(a1, x1.x, a2 * x2.x)),
                    fmaf(a0, x0.y, fmaf(a1, x1.y, a2 * x2.y)),
                    fmaf(a0, x0.z, fmaf(a1, x1.z, a2 * x2.z)),
                    fmaf(a0, x0.w, fmaf(a1, x1.w, a2 * x2.w))
                );
            }
        } else {
            for (uint32_t d = tid; d < hidden; d += blockDim.x) {
                dst[d] = fmaf(a0, T::load1(s0, d), fmaf(a1, T::load1(s1, d), a2 * T::load1(s2, d)));
            }
        }
        return;
    }

    __shared__ float s_w[8];
    if (aligned4 && hidden <= 3072u) {
        uint32_t h4 = hidden >> 2;
        const Vec4* p0 = reinterpret_cast<const Vec4*>(s0);
        const Vec4* p1 = reinterpret_cast<const Vec4*>(s1);
        const Vec4* p2 = reinterpret_cast<const Vec4*>(s2);
        const float4* pw = reinterpret_cast<const float4*>(norm_w);
        float4* po = reinterpret_cast<float4*>(dst);

        float4 vreg[3];
        float sq = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 3u; ++k) {
            uint32_t i = tid + k * 256u;
            if (i < h4) {
                float4 x0 = T::ldg4(p0, i);
                float4 x1 = T::ldg4(p1, i);
                float4 x2 = T::ldg4(p2, i);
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
        float v = fmaf(a0, T::load1(s0, d), fmaf(a1, T::load1(s1, d), a2 * T::load1(s2, d)));
        sq = fmaf(v, v, sq);
    }
    float tot = nc_block256_sum(sq, s_w);
    float inv = rsqrtf(tot / static_cast<float>(hidden) + eps);
    for (uint32_t d = tid; d < hidden; d += blockDim.x) {
        float v = fmaf(a0, T::load1(s0, d), fmaf(a1, T::load1(s1, d), a2 * T::load1(s2, d)));
        dst[d] = v * inv * norm_w[d];
    }
}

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
    nc_wide_read_rmsnorm_impl<false>(out, streams, a0, a1, a2, norm_w, rows, hidden, eps);
}

extern "C" __global__ void smalltide_nemochonk_wide_read_rmsnorm_bf16s(
    float* __restrict__ out,
    const uint16_t* __restrict__ streams_bf16,
    float a0,
    float a1,
    float a2,
    const float* __restrict__ norm_w,
    uint32_t rows,
    uint32_t hidden,
    float eps
) {
    nc_wide_read_rmsnorm_impl<true>(out, streams_bf16, a0, a1, a2, norm_w, rows, hidden, eps);
}

// Grid: (rows, 1, 1), Block: 256.
// Reads `streams [rows, 3, hidden]` ONCE and produces BOTH `out_a` and `out_b`.
template <bool STREAMS_BF16>
__device__ __forceinline__ void nc_wide_read_dual_rmsnorm_impl(
    float* __restrict__ out_a,
    float* __restrict__ out_b,
    const typename NcStreamTraits<STREAMS_BF16>::Scalar* __restrict__ streams,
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
    using T = NcStreamTraits<STREAMS_BF16>;
    using Scalar = typename T::Scalar;
    using Vec4 = typename T::Vec4;

    uint32_t r = blockIdx.x;
    if (r >= rows) return;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;

    const Scalar* s0 = streams + static_cast<size_t>(r) * 3u * hidden;
    const Scalar* s1 = s0 + hidden;
    const Scalar* s2 = s1 + hidden;
    float* dst_a = out_a + static_cast<size_t>(r) * hidden;
    float* dst_b = out_b + static_cast<size_t>(r) * hidden;

    __shared__ float s_red[2][8];
    __shared__ float s_inv[2];

    bool aligned4 = ((hidden & 3u) == 0u)
        && ((reinterpret_cast<uintptr_t>(streams) & (sizeof(Vec4) - 1u)) == 0u)
        && ((reinterpret_cast<uintptr_t>(out_a) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(out_b) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(norm_w_a) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(norm_w_b) & 15u) == 0u);

    if (aligned4 && hidden <= 3072u) {
        uint32_t h4 = hidden >> 2;
        const Vec4* p0 = reinterpret_cast<const Vec4*>(s0);
        const Vec4* p1 = reinterpret_cast<const Vec4*>(s1);
        const Vec4* p2 = reinterpret_cast<const Vec4*>(s2);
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
                float4 x0 = T::ldg4(p0, i);
                float4 x1 = T::ldg4(p1, i);
                float4 x2 = T::ldg4(p2, i);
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
        float x0 = T::load1(s0, d), x1 = T::load1(s1, d), x2 = T::load1(s2, d);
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
        float x0 = T::load1(s0, d), x1 = T::load1(s1, d), x2 = T::load1(s2, d);
        float a = fmaf(aa0, x0, fmaf(aa1, x1, aa2 * x2));
        float b = fmaf(ab0, x0, fmaf(ab1, x1, ab2 * x2));
        dst_a[d] = a * ia * norm_w_a[d];
        dst_b[d] = b * ib * norm_w_b[d];
    }
}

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
    nc_wide_read_dual_rmsnorm_impl<false>(
        out_a, out_b, streams, aa0, aa1, aa2, norm_w_a, ab0, ab1, ab2, norm_w_b, rows, hidden, eps
    );
}

extern "C" __global__ void smalltide_nemochonk_wide_read_dual_rmsnorm_bf16s(
    float* __restrict__ out_a,
    float* __restrict__ out_b,
    const uint16_t* __restrict__ streams_bf16,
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
    nc_wide_read_dual_rmsnorm_impl<true>(
        out_a, out_b, streams_bf16, aa0, aa1, aa2, norm_w_a, ab0, ab1, ab2, norm_w_b, rows, hidden, eps
    );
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
template <bool STREAMS_BF16>
__device__ __forceinline__ void nc_wide_write_read_rmsnorm_impl(
    float* __restrict__ out,
    typename NcStreamTraits<STREAMS_BF16>::Scalar* __restrict__ streams,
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
    using T = NcStreamTraits<STREAMS_BF16>;
    using Scalar = typename T::Scalar;
    using Vec4 = typename T::Vec4;

    uint32_t r = blockIdx.x;
    if (r >= rows) return;
    uint32_t tid = threadIdx.x;

    Scalar* s0 = streams + static_cast<size_t>(r) * 3u * hidden;
    Scalar* s1 = s0 + hidden;
    Scalar* s2 = s1 + hidden;
    const float* u1 = update + static_cast<size_t>(r) * hidden;
    const float* u2 = (add_update2 != nullptr) ? (add_update2 + static_cast<size_t>(r) * hidden) : nullptr;
    float* dst = out + static_cast<size_t>(r) * hidden;
    __shared__ float s_warp[8];

    bool aligned4 = ((hidden & 3u) == 0u)
        && ((reinterpret_cast<uintptr_t>(streams) & (sizeof(Vec4) - 1u)) == 0u)
        && ((reinterpret_cast<uintptr_t>(update) & 15u) == 0u)
        && (add_update2 == nullptr || (reinterpret_cast<uintptr_t>(add_update2) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u)
        && (norm_w == nullptr || (reinterpret_cast<uintptr_t>(norm_w) & 15u) == 0u);

    if (aligned4 && hidden <= 3072u) {
        uint32_t h4 = hidden >> 2;
        Vec4* p0 = reinterpret_cast<Vec4*>(s0);
        Vec4* p1 = reinterpret_cast<Vec4*>(s1);
        Vec4* p2 = reinterpret_cast<Vec4*>(s2);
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
                float4 x0 = T::load4(p0, i);
                float4 x1 = T::load4(p1, i);
                float4 x2 = T::load4(p2, i);
                float4 nx0 = make_float4(fmaf(g0, x0.x, w0 * uv.x), fmaf(g0, x0.y, w0 * uv.y), fmaf(g0, x0.z, w0 * uv.z), fmaf(g0, x0.w, w0 * uv.w));
                float4 nx1 = make_float4(fmaf(g1, x1.x, w1 * uv.x), fmaf(g1, x1.y, w1 * uv.y), fmaf(g1, x1.z, w1 * uv.z), fmaf(g1, x1.w, w1 * uv.w));
                float4 nx2 = make_float4(fmaf(g2, x2.x, w2 * uv.x), fmaf(g2, x2.y, w2 * uv.y), fmaf(g2, x2.z, w2 * uv.z), fmaf(g2, x2.w, w2 * uv.w));
                T::store4(p0, i, nx0);
                T::store4(p1, i, nx1);
                T::store4(p2, i, nx2);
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
        float nx0 = fmaf(g0, T::load1(s0, d), w0 * u);
        float nx1 = fmaf(g1, T::load1(s1, d), w1 * u);
        float nx2 = fmaf(g2, T::load1(s2, d), w2 * u);
        T::store1(s0, d, nx0); T::store1(s1, d, nx1); T::store1(s2, d, nx2);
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
        float m = fmaf(a0, T::load1(s0, d), fmaf(a1, T::load1(s1, d), a2 * T::load1(s2, d)));
        dst[d] = m * inv * norm_w[d];
    }
}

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
    nc_wide_write_read_rmsnorm_impl<false>(
        out, streams, update, add_update2, g0, g1, g2, w0, w1, w2, a0, a1, a2, norm_w, rows, hidden, eps
    );
}

extern "C" __global__ void smalltide_nemochonk_wide_write_read_rmsnorm_bf16s(
    float* __restrict__ out,
    uint16_t* __restrict__ streams_bf16,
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
    nc_wide_write_read_rmsnorm_impl<true>(
        out, streams_bf16, update, add_update2, g0, g1, g2, w0, w1, w2, a0, a1, a2, norm_w, rows, hidden, eps
    );
}

// Fused `wide_write` + immediately following `wide_read_dual_rmsnorm`.
// Grid: (rows, 1, 1), Block: 256.
template <bool STREAMS_BF16>
__device__ __forceinline__ void nc_wide_write_read_dual_rmsnorm_impl(
    float* __restrict__ out_a,
    float* __restrict__ out_b,
    typename NcStreamTraits<STREAMS_BF16>::Scalar* __restrict__ streams,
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
    using T = NcStreamTraits<STREAMS_BF16>;
    using Scalar = typename T::Scalar;
    using Vec4 = typename T::Vec4;

    uint32_t r = blockIdx.x;
    if (r >= rows) return;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;

    Scalar* s0 = streams + static_cast<size_t>(r) * 3u * hidden;
    Scalar* s1 = s0 + hidden;
    Scalar* s2 = s1 + hidden;
    const float* u1 = update + static_cast<size_t>(r) * hidden;
    const float* u2 = (add_update2 != nullptr) ? (add_update2 + static_cast<size_t>(r) * hidden) : nullptr;
    float* dst_a = out_a + static_cast<size_t>(r) * hidden;
    float* dst_b = out_b + static_cast<size_t>(r) * hidden;

    __shared__ float s_red[2][8];
    __shared__ float s_inv[2];

    bool aligned4 = ((hidden & 3u) == 0u)
        && ((reinterpret_cast<uintptr_t>(streams) & (sizeof(Vec4) - 1u)) == 0u)
        && ((reinterpret_cast<uintptr_t>(update) & 15u) == 0u)
        && (add_update2 == nullptr || (reinterpret_cast<uintptr_t>(add_update2) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(out_a) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(out_b) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(norm_w_a) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(norm_w_b) & 15u) == 0u);
    st_pdl_wait();

    if (aligned4 && hidden <= 3072u) {
        uint32_t h4 = hidden >> 2;
        Vec4* p0 = reinterpret_cast<Vec4*>(s0);
        Vec4* p1 = reinterpret_cast<Vec4*>(s1);
        Vec4* p2 = reinterpret_cast<Vec4*>(s2);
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
                float4 x0 = T::load4(p0, i);
                float4 x1 = T::load4(p1, i);
                float4 x2 = T::load4(p2, i);
                float4 nx0 = make_float4(fmaf(g0, x0.x, w0 * uv.x), fmaf(g0, x0.y, w0 * uv.y), fmaf(g0, x0.z, w0 * uv.z), fmaf(g0, x0.w, w0 * uv.w));
                float4 nx1 = make_float4(fmaf(g1, x1.x, w1 * uv.x), fmaf(g1, x1.y, w1 * uv.y), fmaf(g1, x1.z, w1 * uv.z), fmaf(g1, x1.w, w1 * uv.w));
                float4 nx2 = make_float4(fmaf(g2, x2.x, w2 * uv.x), fmaf(g2, x2.y, w2 * uv.y), fmaf(g2, x2.z, w2 * uv.z), fmaf(g2, x2.w, w2 * uv.w));
                T::store4(p0, i, nx0);
                T::store4(p1, i, nx1);
                T::store4(p2, i, nx2);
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
        float nx0 = fmaf(g0, T::load1(s0, d), w0 * u);
        float nx1 = fmaf(g1, T::load1(s1, d), w1 * u);
        float nx2 = fmaf(g2, T::load1(s2, d), w2 * u);
        T::store1(s0, d, nx0); T::store1(s1, d, nx1); T::store1(s2, d, nx2);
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
        float x0 = T::load1(s0, d), x1 = T::load1(s1, d), x2 = T::load1(s2, d);
        float a = fmaf(aa0, x0, fmaf(aa1, x1, aa2 * x2));
        float b = fmaf(ab0, x0, fmaf(ab1, x1, ab2 * x2));
        dst_a[d] = a * ia * norm_w_a[d];
        dst_b[d] = b * ib * norm_w_b[d];
    }
}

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
    nc_wide_write_read_dual_rmsnorm_impl<false>(
        out_a, out_b, streams, update, add_update2,
        g0, g1, g2, w0, w1, w2,
        aa0, aa1, aa2, norm_w_a,
        ab0, ab1, ab2, norm_w_b,
        rows, hidden, eps
    );
}

extern "C" __global__ void smalltide_nemochonk_wide_write_read_dual_rmsnorm_bf16s(
    float* __restrict__ out_a,
    float* __restrict__ out_b,
    uint16_t* __restrict__ streams_bf16,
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
    nc_wide_write_read_dual_rmsnorm_impl<true>(
        out_a, out_b, streams_bf16, update, add_update2,
        g0, g1, g2, w0, w1, w2,
        aa0, aa1, aa2, norm_w_a,
        ab0, ab1, ab2, norm_w_b,
        rows, hidden, eps
    );
}

// ---------------------------------------------------------------------------
// 1b. Fused `wide_write_read(_dual)_rmsnorm` + per-row FP8 E4M3FN + BF16 quant
//     Matches `smalltide_f32_to_fp8_rows` & `smalltide_f32_to_bf16` bit-for-bit!
//     Nullable outputs allow skipping unused FP32 `x_mix` / `x_sc` / `x_ffn` writes.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float nc_block256_max(float v, float* s_max) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    uint32_t n_warps = blockDim.x >> 5;
    v = wave32_max(v);
    if (lane == 0u) s_max[wid] = v;
    __syncthreads();
    float w = (lane < n_warps) ? s_max[lane] : 0.0f;
    return wave32_max(w);
}

__device__ __forceinline__ uint32_t nc_pack_fp8x4_e4m3fn(float4 v, float inv) {
    float a0 = v.x * inv, a1 = v.y * inv, a2 = v.z * inv, a3 = v.w * inv;
#if __CUDA_ARCH__ >= 890
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(a0), "f"(a1));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(a2), "f"(a3));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
#else
    uint32_t b0 = encode_fp8_e4m3fn(a0);
    uint32_t b1 = encode_fp8_e4m3fn(a1);
    uint32_t b2 = encode_fp8_e4m3fn(a2);
    uint32_t b3 = encode_fp8_e4m3fn(a3);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
#endif
}

__device__ __forceinline__ uint8_t nc_pack_fp8x1_e4m3fn(float v, float inv) {
    float a = v * inv;
#if __CUDA_ARCH__ >= 890
    uint16_t lo;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(a), "f"(0.0f));
    return static_cast<uint8_t>(lo & 0xFFu);
#else
    return encode_fp8_e4m3fn(a);
#endif
}

// Grid: (rows, 1, 1), Block: 256.
template <bool UPD_BF16>
__device__ __forceinline__ void nc_wide_write_read_rmsnorm_quant_bf16s_impl(
    float* __restrict__ out_f32,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_fp8_scale,
    uint16_t* __restrict__ out_bf16,
    uint16_t* __restrict__ streams_bf16,
    const typename NcStreamTraits<UPD_BF16>::Scalar* __restrict__ update,
    const typename NcStreamTraits<UPD_BF16>::Scalar* __restrict__ add_update2,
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
    using T = NcStreamTraits<true>;
    using Scalar = typename T::Scalar;
    using Vec4 = typename T::Vec4;
    using U = NcStreamTraits<UPD_BF16>;
    using UScalar = typename U::Scalar;
    using UVec4 = typename U::Vec4;

    uint32_t r = blockIdx.x;
    if (r >= rows) return;
    uint32_t tid = threadIdx.x;

    Scalar* s0 = streams_bf16 + static_cast<size_t>(r) * 3u * hidden;
    Scalar* s1 = s0 + hidden;
    Scalar* s2 = s1 + hidden;
    const UScalar* u1 = update + static_cast<size_t>(r) * hidden;
    const UScalar* u2 = (add_update2 != nullptr) ? (add_update2 + static_cast<size_t>(r) * hidden) : nullptr;
    float* dst_f32 = (out_f32 != nullptr) ? (out_f32 + static_cast<size_t>(r) * hidden) : nullptr;
    uint8_t* dst_fp8 = (out_fp8 != nullptr) ? (out_fp8 + static_cast<size_t>(r) * hidden) : nullptr;
    uint16_t* dst_bf16 = (out_bf16 != nullptr) ? (out_bf16 + static_cast<size_t>(r) * hidden) : nullptr;
    __shared__ float s_warp[8];
    __shared__ float s_max[8];

    bool aligned4 = ((hidden & 3u) == 0u)
        && ((reinterpret_cast<uintptr_t>(streams_bf16) & (sizeof(Vec4) - 1u)) == 0u)
        && ((reinterpret_cast<uintptr_t>(update) & (sizeof(UVec4) - 1u)) == 0u)
        && (add_update2 == nullptr || (reinterpret_cast<uintptr_t>(add_update2) & (sizeof(UVec4) - 1u)) == 0u)
        && (out_f32 == nullptr || (reinterpret_cast<uintptr_t>(out_f32) & 15u) == 0u)
        && (out_fp8 == nullptr || (reinterpret_cast<uintptr_t>(out_fp8) & 3u) == 0u)
        && (out_bf16 == nullptr || (reinterpret_cast<uintptr_t>(out_bf16) & 7u) == 0u)
        && ((reinterpret_cast<uintptr_t>(norm_w) & 15u) == 0u);

    if (aligned4 && hidden <= 3072u) {
        uint32_t h4 = hidden >> 2;
        Vec4* p0 = reinterpret_cast<Vec4*>(s0);
        Vec4* p1 = reinterpret_cast<Vec4*>(s1);
        Vec4* p2 = reinterpret_cast<Vec4*>(s2);
        const UVec4* pu1 = reinterpret_cast<const UVec4*>(u1);
        const UVec4* pu2 = reinterpret_cast<const UVec4*>(u2);
        const float4* pw = reinterpret_cast<const float4*>(norm_w);
        float4* po_f32 = reinterpret_cast<float4*>(dst_f32);
        uint32_t* po_fp8 = reinterpret_cast<uint32_t*>(dst_fp8);
        uint2* po_bf16 = reinterpret_cast<uint2*>(dst_bf16);
        st_pdl_wait();

        float4 vreg[3];
        float sq = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 3u; ++k) {
            uint32_t i = tid + k * 256u;
            if (i < h4) {
                float4 uv = U::ldg4(pu1, i);
                if (pu2 != nullptr) {
                    float4 uv2 = U::ldg4(pu2, i);
                    uv.x += uv2.x; uv.y += uv2.y; uv.z += uv2.z; uv.w += uv2.w;
                }
                float4 x0 = T::load4(p0, i);
                float4 x1 = T::load4(p1, i);
                float4 x2 = T::load4(p2, i);
                float4 nx0 = make_float4(fmaf(g0, x0.x, w0 * uv.x), fmaf(g0, x0.y, w0 * uv.y), fmaf(g0, x0.z, w0 * uv.z), fmaf(g0, x0.w, w0 * uv.w));
                float4 nx1 = make_float4(fmaf(g1, x1.x, w1 * uv.x), fmaf(g1, x1.y, w1 * uv.y), fmaf(g1, x1.z, w1 * uv.z), fmaf(g1, x1.w, w1 * uv.w));
                float4 nx2 = make_float4(fmaf(g2, x2.x, w2 * uv.x), fmaf(g2, x2.y, w2 * uv.y), fmaf(g2, x2.z, w2 * uv.z), fmaf(g2, x2.w, w2 * uv.w));
                T::store4(p0, i, nx0);
                T::store4(p1, i, nx1);
                T::store4(p2, i, nx2);
                float4 m = make_float4(
                    fmaf(a0, nx0.x, fmaf(a1, nx1.x, a2 * nx2.x)),
                    fmaf(a0, nx0.y, fmaf(a1, nx1.y, a2 * nx2.y)),
                    fmaf(a0, nx0.z, fmaf(a1, nx1.z, a2 * nx2.z)),
                    fmaf(a0, nx0.w, fmaf(a1, nx1.w, a2 * nx2.w))
                );
                vreg[k] = m;
                sq = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, fmaf(m.w, m.w, sq))));
            }
        }

        float tot = nc_block256_sum(sq, s_warp);
        float inv = rsqrtf(tot / static_cast<float>(hidden) + eps);
        float amax = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 3u; ++k) {
            uint32_t i = tid + k * 256u;
            if (i < h4) {
                float4 w4 = __ldg(pw + i);
                float4 m = vreg[k];
                float4 y = make_float4(m.x * inv * w4.x, m.y * inv * w4.y, m.z * inv * w4.z, m.w * inv * w4.w);
                vreg[k] = y;
                if (po_f32 != nullptr) po_f32[i] = y;
                if (po_bf16 != nullptr) {
                    po_bf16[i] = make_uint2(pack_bf16x2_rne(y.x, y.y), pack_bf16x2_rne(y.z, y.w));
                }
                if (po_fp8 != nullptr) {
                    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w))));
                }
            }
        }
        if (po_fp8 != nullptr) {
            float row_max = nc_block256_max(amax, s_max);
            float scale = (row_max > 1e-12f) ? (row_max / 448.0f) : 1.0f;
            float inv_q = (row_max > 1e-12f) ? (448.0f / row_max) : 0.0f;
            if (tid == 0u) out_fp8_scale[r] = scale;
            #pragma unroll
            for (uint32_t k = 0u; k < 3u; ++k) {
                uint32_t i = tid + k * 256u;
                if (i < h4) {
                    po_fp8[i] = nc_pack_fp8x4_e4m3fn(vreg[k], inv_q);
                }
            }
        }
        return;
    }

    st_pdl_wait();
    float sq = 0.0f;
    for (uint32_t d = tid; d < hidden; d += blockDim.x) {
        float u = U::load1(u1, d) + ((u2 != nullptr) ? U::load1(u2, d) : 0.0f);
        float nx0 = fmaf(g0, T::load1(s0, d), w0 * u);
        float nx1 = fmaf(g1, T::load1(s1, d), w1 * u);
        float nx2 = fmaf(g2, T::load1(s2, d), w2 * u);
        T::store1(s0, d, nx0); T::store1(s1, d, nx1); T::store1(s2, d, nx2);
        float m = fmaf(a0, nx0, fmaf(a1, nx1, a2 * nx2));
        sq = fmaf(m, m, sq);
    }
    float tot = nc_block256_sum(sq, s_warp);
    float inv = rsqrtf(tot / static_cast<float>(hidden) + eps);
    float amax = 0.0f;
    for (uint32_t d = tid; d < hidden; d += blockDim.x) {
        float m = fmaf(a0, T::load1(s0, d), fmaf(a1, T::load1(s1, d), a2 * T::load1(s2, d)));
        float y = m * inv * norm_w[d];
        if (dst_f32 != nullptr) dst_f32[d] = y;
        if (dst_bf16 != nullptr) dst_bf16[d] = f32_to_bf16_rne(y);
        if (dst_fp8 != nullptr) amax = fmaxf(amax, fabsf(y));
    }
    if (dst_fp8 != nullptr) {
        float row_max = nc_block256_max(amax, s_max);
        float scale = (row_max > 1e-12f) ? (row_max / 448.0f) : 1.0f;
        float inv_q = (row_max > 1e-12f) ? (448.0f / row_max) : 0.0f;
        if (tid == 0u) out_fp8_scale[r] = scale;
        for (uint32_t d = tid; d < hidden; d += blockDim.x) {
            float m = fmaf(a0, T::load1(s0, d), fmaf(a1, T::load1(s1, d), a2 * T::load1(s2, d)));
            float y = m * inv * norm_w[d];
            dst_fp8[d] = nc_pack_fp8x1_e4m3fn(y, inv_q);
        }
    }
}

extern "C" __global__ void smalltide_nemochonk_wide_write_read_rmsnorm_quant_bf16s(
    float* __restrict__ out_f32,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_fp8_scale,
    uint16_t* __restrict__ out_bf16,
    uint16_t* __restrict__ streams_bf16,
    const float* __restrict__ update,
    const float* __restrict__ add_update2,
    float g0, float g1, float g2,
    float w0, float w1, float w2,
    float a0, float a1, float a2,
    const float* __restrict__ norm_w,
    uint32_t rows, uint32_t hidden, float eps
) {
    nc_wide_write_read_rmsnorm_quant_bf16s_impl<false>(
        out_f32, out_fp8, out_fp8_scale, out_bf16, streams_bf16, update, add_update2,
        g0, g1, g2, w0, w1, w2, a0, a1, a2, norm_w, rows, hidden, eps
    );
}

extern "C" __global__ void smalltide_nemochonk_wide_write_read_rmsnorm_quant_bf16s_ubf16(
    float* __restrict__ out_f32,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_fp8_scale,
    uint16_t* __restrict__ out_bf16,
    uint16_t* __restrict__ streams_bf16,
    const uint16_t* __restrict__ update,
    const uint16_t* __restrict__ add_update2,
    float g0, float g1, float g2,
    float w0, float w1, float w2,
    float a0, float a1, float a2,
    const float* __restrict__ norm_w,
    uint32_t rows, uint32_t hidden, float eps
) {
    nc_wide_write_read_rmsnorm_quant_bf16s_impl<true>(
        out_f32, out_fp8, out_fp8_scale, out_bf16, streams_bf16, update, add_update2,
        g0, g1, g2, w0, w1, w2, a0, a1, a2, norm_w, rows, hidden, eps
    );
}

// Grid: (rows, 1, 1), Block: 256.
template <bool UPD_BF16>
__device__ __forceinline__ void nc_wide_write_read_dual_rmsnorm_quant_bf16s_impl(
    float* __restrict__ out_a_f32,
    uint8_t* __restrict__ out_a_fp8,
    float* __restrict__ out_a_fp8_scale,
    uint16_t* __restrict__ out_a_bf16,
    float* __restrict__ out_b_f32,
    uint8_t* __restrict__ out_b_fp8,
    float* __restrict__ out_b_fp8_scale,
    uint16_t* __restrict__ out_b_bf16,
    uint16_t* __restrict__ streams_bf16,
    const typename NcStreamTraits<UPD_BF16>::Scalar* __restrict__ update,
    const typename NcStreamTraits<UPD_BF16>::Scalar* __restrict__ add_update2,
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
    using T = NcStreamTraits<true>;
    using Scalar = typename T::Scalar;
    using Vec4 = typename T::Vec4;
    using U = NcStreamTraits<UPD_BF16>;
    using UScalar = typename U::Scalar;
    using UVec4 = typename U::Vec4;

    uint32_t r = blockIdx.x;
    if (r >= rows) return;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;

    Scalar* s0 = streams_bf16 + static_cast<size_t>(r) * 3u * hidden;
    Scalar* s1 = s0 + hidden;
    Scalar* s2 = s1 + hidden;
    const UScalar* u1 = update + static_cast<size_t>(r) * hidden;
    const UScalar* u2 = (add_update2 != nullptr) ? (add_update2 + static_cast<size_t>(r) * hidden) : nullptr;
    float* dst_af = (out_a_f32 != nullptr) ? (out_a_f32 + static_cast<size_t>(r) * hidden) : nullptr;
    uint8_t* dst_a8 = (out_a_fp8 != nullptr) ? (out_a_fp8 + static_cast<size_t>(r) * hidden) : nullptr;
    uint16_t* dst_a16 = (out_a_bf16 != nullptr) ? (out_a_bf16 + static_cast<size_t>(r) * hidden) : nullptr;
    float* dst_bf = (out_b_f32 != nullptr) ? (out_b_f32 + static_cast<size_t>(r) * hidden) : nullptr;
    uint8_t* dst_b8 = (out_b_fp8 != nullptr) ? (out_b_fp8 + static_cast<size_t>(r) * hidden) : nullptr;
    uint16_t* dst_b16 = (out_b_bf16 != nullptr) ? (out_b_bf16 + static_cast<size_t>(r) * hidden) : nullptr;

    __shared__ float s_red[2][8];
    __shared__ float s_max[2][8];
    __shared__ float s_inv[2];

    bool aligned4 = ((hidden & 3u) == 0u)
        && ((reinterpret_cast<uintptr_t>(streams_bf16) & (sizeof(Vec4) - 1u)) == 0u)
        && ((reinterpret_cast<uintptr_t>(update) & (sizeof(UVec4) - 1u)) == 0u)
        && (add_update2 == nullptr || (reinterpret_cast<uintptr_t>(add_update2) & (sizeof(UVec4) - 1u)) == 0u)
        && (out_a_f32 == nullptr || (reinterpret_cast<uintptr_t>(out_a_f32) & 15u) == 0u)
        && (out_a_fp8 == nullptr || (reinterpret_cast<uintptr_t>(out_a_fp8) & 3u) == 0u)
        && (out_a_bf16 == nullptr || (reinterpret_cast<uintptr_t>(out_a_bf16) & 7u) == 0u)
        && (out_b_f32 == nullptr || (reinterpret_cast<uintptr_t>(out_b_f32) & 15u) == 0u)
        && (out_b_fp8 == nullptr || (reinterpret_cast<uintptr_t>(out_b_fp8) & 3u) == 0u)
        && (out_b_bf16 == nullptr || (reinterpret_cast<uintptr_t>(out_b_bf16) & 7u) == 0u)
        && ((reinterpret_cast<uintptr_t>(norm_w_a) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(norm_w_b) & 15u) == 0u);
    st_pdl_wait();

    if (aligned4 && hidden <= 3072u) {
        uint32_t h4 = hidden >> 2;
        Vec4* p0 = reinterpret_cast<Vec4*>(s0);
        Vec4* p1 = reinterpret_cast<Vec4*>(s1);
        Vec4* p2 = reinterpret_cast<Vec4*>(s2);
        const UVec4* pu1 = reinterpret_cast<const UVec4*>(u1);
        const UVec4* pu2 = reinterpret_cast<const UVec4*>(u2);
        const float4* pwa = reinterpret_cast<const float4*>(norm_w_a);
        const float4* pwb = reinterpret_cast<const float4*>(norm_w_b);
        float4* poaf = reinterpret_cast<float4*>(dst_af);
        uint32_t* poa8 = reinterpret_cast<uint32_t*>(dst_a8);
        uint2* poa16 = reinterpret_cast<uint2*>(dst_a16);
        float4* pobf = reinterpret_cast<float4*>(dst_bf);
        uint32_t* pob8 = reinterpret_cast<uint32_t*>(dst_b8);
        uint2* pob16 = reinterpret_cast<uint2*>(dst_b16);

        float4 va[3], vb[3];
        float sq_a = 0.0f, sq_b = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 3u; ++k) {
            uint32_t i = tid + k * 256u;
            if (i < h4) {
                float4 uv = U::ldg4(pu1, i);
                if (pu2 != nullptr) {
                    float4 uv2 = U::ldg4(pu2, i);
                    uv.x += uv2.x; uv.y += uv2.y; uv.z += uv2.z; uv.w += uv2.w;
                }
                float4 x0 = T::load4(p0, i);
                float4 x1 = T::load4(p1, i);
                float4 x2 = T::load4(p2, i);
                float4 nx0 = make_float4(fmaf(g0, x0.x, w0 * uv.x), fmaf(g0, x0.y, w0 * uv.y), fmaf(g0, x0.z, w0 * uv.z), fmaf(g0, x0.w, w0 * uv.w));
                float4 nx1 = make_float4(fmaf(g1, x1.x, w1 * uv.x), fmaf(g1, x1.y, w1 * uv.y), fmaf(g1, x1.z, w1 * uv.z), fmaf(g1, x1.w, w1 * uv.w));
                float4 nx2 = make_float4(fmaf(g2, x2.x, w2 * uv.x), fmaf(g2, x2.y, w2 * uv.y), fmaf(g2, x2.z, w2 * uv.z), fmaf(g2, x2.w, w2 * uv.w));
                T::store4(p0, i, nx0);
                T::store4(p1, i, nx1);
                T::store4(p2, i, nx2);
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
        float amax_a = 0.0f, amax_b = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 3u; ++k) {
            uint32_t i = tid + k * 256u;
            if (i < h4) {
                float4 w4a = __ldg(pwa + i);
                float4 w4b = __ldg(pwb + i);
                float4 a = va[k];
                float4 b = vb[k];
                float4 ya = make_float4(a.x * ia * w4a.x, a.y * ia * w4a.y, a.z * ia * w4a.z, a.w * ia * w4a.w);
                float4 yb = make_float4(b.x * ib * w4b.x, b.y * ib * w4b.y, b.z * ib * w4b.z, b.w * ib * w4b.w);
                va[k] = ya;
                vb[k] = yb;
                if (poaf != nullptr) poaf[i] = ya;
                if (pobf != nullptr) pobf[i] = yb;
                if (poa16 != nullptr) poa16[i] = make_uint2(pack_bf16x2_rne(ya.x, ya.y), pack_bf16x2_rne(ya.z, ya.w));
                if (pob16 != nullptr) pob16[i] = make_uint2(pack_bf16x2_rne(yb.x, yb.y), pack_bf16x2_rne(yb.z, yb.w));
                if (poa8 != nullptr) {
                    amax_a = fmaxf(amax_a, fmaxf(fmaxf(fabsf(ya.x), fabsf(ya.y)), fmaxf(fabsf(ya.z), fabsf(ya.w))));
                }
                if (pob8 != nullptr) {
                    amax_b = fmaxf(amax_b, fmaxf(fmaxf(fabsf(yb.x), fabsf(yb.y)), fmaxf(fabsf(yb.z), fabsf(yb.w))));
                }
            }
        }
        if (poa8 != nullptr || pob8 != nullptr) {
            float ma = wave32_max(amax_a);
            float mb = wave32_max(amax_b);
            if (lane == 0u) {
                s_max[0][wid] = ma;
                s_max[1][wid] = mb;
            }
            __syncthreads();
            float rma = wave32_max((lane < 8u) ? s_max[0][lane] : 0.0f);
            float rmb = wave32_max((lane < 8u) ? s_max[1][lane] : 0.0f);
            if (poa8 != nullptr) {
                float scale_a = (rma > 1e-12f) ? (rma / 448.0f) : 1.0f;
                float inv_qa = (rma > 1e-12f) ? (448.0f / rma) : 0.0f;
                if (tid == 0u) out_a_fp8_scale[r] = scale_a;
                #pragma unroll
                for (uint32_t k = 0u; k < 3u; ++k) {
                    uint32_t i = tid + k * 256u;
                    if (i < h4) poa8[i] = nc_pack_fp8x4_e4m3fn(va[k], inv_qa);
                }
            }
            if (pob8 != nullptr) {
                float scale_b = (rmb > 1e-12f) ? (rmb / 448.0f) : 1.0f;
                float inv_qb = (rmb > 1e-12f) ? (448.0f / rmb) : 0.0f;
                if (tid == 0u) out_b_fp8_scale[r] = scale_b;
                #pragma unroll
                for (uint32_t k = 0u; k < 3u; ++k) {
                    uint32_t i = tid + k * 256u;
                    if (i < h4) pob8[i] = nc_pack_fp8x4_e4m3fn(vb[k], inv_qb);
                }
            }
        }
        return;
    }

    float sq_a = 0.0f, sq_b = 0.0f;
    for (uint32_t d = tid; d < hidden; d += blockDim.x) {
        float u = U::load1(u1, d) + ((u2 != nullptr) ? U::load1(u2, d) : 0.0f);
        float nx0 = fmaf(g0, T::load1(s0, d), w0 * u);
        float nx1 = fmaf(g1, T::load1(s1, d), w1 * u);
        float nx2 = fmaf(g2, T::load1(s2, d), w2 * u);
        T::store1(s0, d, nx0); T::store1(s1, d, nx1); T::store1(s2, d, nx2);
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
    float amax_a = 0.0f, amax_b = 0.0f;
    for (uint32_t d = tid; d < hidden; d += blockDim.x) {
        float x0 = T::load1(s0, d), x1 = T::load1(s1, d), x2 = T::load1(s2, d);
        float ya = fmaf(aa0, x0, fmaf(aa1, x1, aa2 * x2)) * ia * norm_w_a[d];
        float yb = fmaf(ab0, x0, fmaf(ab1, x1, ab2 * x2)) * ib * norm_w_b[d];
        if (dst_af != nullptr) dst_af[d] = ya;
        if (dst_bf != nullptr) dst_bf[d] = yb;
        if (dst_a16 != nullptr) dst_a16[d] = f32_to_bf16_rne(ya);
        if (dst_b16 != nullptr) dst_b16[d] = f32_to_bf16_rne(yb);
        if (dst_a8 != nullptr) amax_a = fmaxf(amax_a, fabsf(ya));
        if (dst_b8 != nullptr) amax_b = fmaxf(amax_b, fabsf(yb));
    }
    if (dst_a8 != nullptr || dst_b8 != nullptr) {
        float ma = wave32_max(amax_a);
        float mb = wave32_max(amax_b);
        if (lane == 0u) {
            s_max[0][wid] = ma;
            s_max[1][wid] = mb;
        }
        __syncthreads();
        float rma = wave32_max((lane < 8u) ? s_max[0][lane] : 0.0f);
        float rmb = wave32_max((lane < 8u) ? s_max[1][lane] : 0.0f);
        if (dst_a8 != nullptr) {
            float scale_a = (rma > 1e-12f) ? (rma / 448.0f) : 1.0f;
            float inv_qa = (rma > 1e-12f) ? (448.0f / rma) : 0.0f;
            if (tid == 0u) out_a_fp8_scale[r] = scale_a;
            for (uint32_t d = tid; d < hidden; d += blockDim.x) {
                float x0 = T::load1(s0, d), x1 = T::load1(s1, d), x2 = T::load1(s2, d);
                float ya = fmaf(aa0, x0, fmaf(aa1, x1, aa2 * x2)) * ia * norm_w_a[d];
                dst_a8[d] = nc_pack_fp8x1_e4m3fn(ya, inv_qa);
            }
        }
        if (dst_b8 != nullptr) {
            float scale_b = (rmb > 1e-12f) ? (rmb / 448.0f) : 1.0f;
            float inv_qb = (rmb > 1e-12f) ? (448.0f / rmb) : 0.0f;
            if (tid == 0u) out_b_fp8_scale[r] = scale_b;
            for (uint32_t d = tid; d < hidden; d += blockDim.x) {
                float x0 = T::load1(s0, d), x1 = T::load1(s1, d), x2 = T::load1(s2, d);
                float yb = fmaf(ab0, x0, fmaf(ab1, x1, ab2 * x2)) * ib * norm_w_b[d];
                dst_b8[d] = nc_pack_fp8x1_e4m3fn(yb, inv_qb);
            }
        }
    }
}

extern "C" __global__ void smalltide_nemochonk_wide_write_read_dual_rmsnorm_quant_bf16s(
    float* __restrict__ out_a_f32,
    uint8_t* __restrict__ out_a_fp8,
    float* __restrict__ out_a_fp8_scale,
    uint16_t* __restrict__ out_a_bf16,
    float* __restrict__ out_b_f32,
    uint8_t* __restrict__ out_b_fp8,
    float* __restrict__ out_b_fp8_scale,
    uint16_t* __restrict__ out_b_bf16,
    uint16_t* __restrict__ streams_bf16,
    const float* __restrict__ update,
    const float* __restrict__ add_update2,
    float g0, float g1, float g2,
    float w0, float w1, float w2,
    float aa0, float aa1, float aa2,
    const float* __restrict__ norm_w_a,
    float ab0, float ab1, float ab2,
    const float* __restrict__ norm_w_b,
    uint32_t rows, uint32_t hidden, float eps
) {
    nc_wide_write_read_dual_rmsnorm_quant_bf16s_impl<false>(
        out_a_f32, out_a_fp8, out_a_fp8_scale, out_a_bf16,
        out_b_f32, out_b_fp8, out_b_fp8_scale, out_b_bf16,
        streams_bf16, update, add_update2,
        g0, g1, g2, w0, w1, w2,
        aa0, aa1, aa2, norm_w_a, ab0, ab1, ab2, norm_w_b,
        rows, hidden, eps
    );
}

extern "C" __global__ void smalltide_nemochonk_wide_write_read_dual_rmsnorm_quant_bf16s_ubf16(
    float* __restrict__ out_a_f32,
    uint8_t* __restrict__ out_a_fp8,
    float* __restrict__ out_a_fp8_scale,
    uint16_t* __restrict__ out_a_bf16,
    float* __restrict__ out_b_f32,
    uint8_t* __restrict__ out_b_fp8,
    float* __restrict__ out_b_fp8_scale,
    uint16_t* __restrict__ out_b_bf16,
    uint16_t* __restrict__ streams_bf16,
    const uint16_t* __restrict__ update,
    const uint16_t* __restrict__ add_update2,
    float g0, float g1, float g2,
    float w0, float w1, float w2,
    float aa0, float aa1, float aa2,
    const float* __restrict__ norm_w_a,
    float ab0, float ab1, float ab2,
    const float* __restrict__ norm_w_b,
    uint32_t rows, uint32_t hidden, float eps
) {
    nc_wide_write_read_dual_rmsnorm_quant_bf16s_impl<true>(
        out_a_f32, out_a_fp8, out_a_fp8_scale, out_a_bf16,
        out_b_f32, out_b_fp8, out_b_fp8_scale, out_b_bf16,
        streams_bf16, update, add_update2,
        g0, g1, g2, w0, w1, w2,
        aa0, aa1, aa2, norm_w_a, ab0, ab1, ab2, norm_w_b,
        rows, hidden, eps
    );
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

// Batched single-row GDP recurrence across `batch_size <= 8` lanes (in-place state update per lane).
// Grid: (num_heads, 8, batch_size), Block: 64 (2 warps/block, 4 v-rows/warp -> 1536 CTAs for H=24, B=8).
extern "C" __global__ void smalltide_nemochonk_gdp_recurrent_batch_f32(
    float* __restrict__ out,
    NcPtrBatch8 states,
    const float* __restrict__ qkv_conv,
    const float* __restrict__ a_raw,
    const float* __restrict__ b_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    uint32_t num_heads,
    uint32_t num_householder,
    float decay_lower_bound,
    uint32_t batch_size
) {
    uint32_t h = blockIdx.x;
    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t v0 = blockIdx.y * 8u + wid * 4u;
    uint32_t b = blockIdx.z;
    if (b >= batch_size || h >= num_heads || v0 + 3u >= 64u) return;

    float a_log_exp = expf(a_log[h]);
    float dt_b = dt_bias[h];
    st_pdl_wait();

    float* state = reinterpret_cast<float*>(states.ptr[b]);
    const float4* sin4 = reinterpret_cast<const float4*>(state);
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

    const float* tok_qkv = qkv_conv + static_cast<size_t>(b) * qkv_stride;
    nc_gdp_step_block(
        s0, s1, s2, s3,
        tok_qkv,
        a_raw + static_cast<size_t>(b) * num_heads,
        b_raw + static_cast<size_t>(b) * b_stride,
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
        float* dst = out + (static_cast<size_t>(b) * num_heads + h) * 64u + v0;
        dst[0] = o0;
        dst[1] = o1;
        dst[2] = o2;
        dst[3] = o3;
    }

    float4* sout4 = reinterpret_cast<float4*>(state);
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
// Computes exact FP32 WY factors `T = (I + A)^{-1}` via 3-block parallel 16x16 inversion +
// exact FP32 Schur combine, pre-decayed `k16 = K * exp(gc_last - gc_t)`, FP16 `u16 = T @ (beta*V)`,
// and causal-decayed `qk16 = mask(Q @ K^T * exp(gc_t - gc_u))` ONCE per chunk (instead of 8x in Stage 2!).
// Grid: (24, ceil(rows / 16), 1), Block: 128 (4 warps). Static SMEM = 32.1 KB (3 CTAs/SM on Blackwell!).
template <bool QKV_BF16>
__device__ __forceinline__ void nemochonk_gdp_chunk_wy_impl(
    uint16_t* __restrict__ w16_out,
    uint16_t* __restrict__ k16_out,
    float* __restrict__ u32_out,
    uint16_t* __restrict__ q16_out,
    uint16_t* __restrict__ qk16_out,
    float* __restrict__ gc_out,
    const void* __restrict__ qkv_conv_raw,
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
    __shared__ uint16_t s_q16[C][132]; //  4,224 B (for hoisting Q @ K^T once per chunk)
    __shared__ float s_a[M][49];       //  9,408 B (upper 3x 16x16 blocks hold FP32 T00,T11,T22 in Step 4)
    __shared__ uint16_t s_t16[M][50];  //  4,800 B (stride 50 u16 = 25 words: 4B aligned, 0 bank conflicts)
    __shared__ float s_gdiff[C][C];    //  1,024 B (precomputed exp(gc[r] - gc[c]) for c <= r)
    __shared__ float s_gc_tok[C];      //     64 B
    __shared__ float s_exp_gc[C];      //     64 B
    __shared__ float s_kdec[C];        //     64 B (precomputed exp(gc_last - gc[t]))
    __shared__ float s_beta[M];        //    192 B
    // Total static SMEM = 32,896 B (~32.1 KB -> fits 3 CTAs/SM on 100 KB/SM Blackwell!).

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
            float4 kv;
            if constexpr (QKV_BF16) {
                const uint16_t* x = reinterpret_cast<const uint16_t*>(qkv_conv_raw) + static_cast<size_t>(t) * QKV_STRIDE + Q_DIM;
                kv = decode_bf16x4(__ldg(reinterpret_cast<const uint2*>(x) + hp * 32u + lane));
            } else {
                const float* x = reinterpret_cast<const float*>(qkv_conv_raw) + static_cast<size_t>(t) * QKV_STRIDE + Q_DIM;
                kv = __ldg(reinterpret_cast<const float4*>(x) + hp * 32u + lane);
            }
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
            float4 qv;
            if constexpr (QKV_BF16) {
                const uint16_t* x = reinterpret_cast<const uint16_t*>(qkv_conv_raw) + static_cast<size_t>(t) * QKV_STRIDE;
                qv = decode_bf16x4(__ldg(reinterpret_cast<const uint2*>(x) + h * 32u + lane));
            } else {
                const float* x = reinterpret_cast<const float*>(qkv_conv_raw) + static_cast<size_t>(t) * QKV_STRIDE;
                qv = __ldg(reinterpret_cast<const float4*>(x) + h * 32u + lane);
            }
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

    // 2b. Precompute 16x16 `s_gdiff[r][c] = exp(gc[r] - gc[c])` LUT (eliminates hundreds of expf calls in Step 3!).
    {
        uint32_t c = tid & 15u;
        uint32_t r0 = tid >> 4;
        uint32_t r1 = r0 + 8u;
        s_gdiff[r0][c] = (c <= r0) ? expf(s_gc_tok[r0] - s_gc_tok[c]) : 0.0f;
        s_gdiff[r1][c] = (c <= r1) ? expf(s_gc_tok[r1] - s_gc_tok[c]) : 0.0f;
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
        uint32_t mt_lo = m_lo / 3u, mt_hi = m_hi / 3u;
        uint32_t ut0 = u_c0 / 3u, ut1 = u_c1 / 3u;
        float bm_lo = s_beta[m_lo];
        float bm_hi = s_beta[m_hi];
        s_a[m_lo][u_c0] = (m_lo < n_m && u_c0 < m_lo) ? (bm_lo * s_gdiff[mt_lo][ut0] * d0) : 0.0f;
        s_a[m_lo][u_c1] = (m_lo < n_m && u_c1 < m_lo) ? (bm_lo * s_gdiff[mt_lo][ut1] * d1) : 0.0f;
        s_a[m_hi][u_c0] = (m_hi < n_m && u_c0 < m_hi) ? (bm_hi * s_gdiff[mt_hi][ut0] * d2) : 0.0f;
        s_a[m_hi][u_c1] = (m_hi < n_m && u_c1 < m_hi) ? (bm_hi * s_gdiff[mt_hi][ut1] * d3) : 0.0f;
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
            float v00 = (u_c0 <= g * 3u + 2u && u_c0 < n_m) ? (d0 * s_gdiff[g][ut0]) : 0.0f;
            float v01 = (u_c1 <= g * 3u + 2u && u_c1 < n_m) ? (d1 * s_gdiff[g][ut1]) : 0.0f;
            uint32_t pk = pack_f16x2_rn(fminf(fmaxf(v00, -65504.0f), 65504.0f), fminf(fmaxf(v01, -65504.0f), 65504.0f));
            *reinterpret_cast<uint32_t*>(qk16_out + (static_cast<size_t>(t0 + g) * H + h) * 48u + u_c0) = pk;
        }
        if (g + 8u < n_tok) {
            float v10 = (u_c0 <= (g + 8u) * 3u + 2u && u_c0 < n_m) ? (d2 * s_gdiff[g + 8u][ut0]) : 0.0f;
            float v11 = (u_c1 <= (g + 8u) * 3u + 2u && u_c1 < n_m) ? (d3 * s_gdiff[g + 8u][ut1]) : 0.0f;
            uint32_t pk = pack_f16x2_rn(fminf(fmaxf(v10, -65504.0f), 65504.0f), fminf(fmaxf(v11, -65504.0f), 65504.0f));
            *reinterpret_cast<uint32_t*>(qk16_out + (static_cast<size_t>(t0 + g + 8u) * H + h) * 48u + u_c0) = pk;
        }
    }
    __syncthreads();

    // 4a. 3-block parallel 16x16 lower-triangular inversion `Tbb = (I + Abb)^{-1}` (warps 0..2, lane < 16 -> 16 serial steps!)
    //     Stores exact FP32 T00, T11, T22 into the dead upper triangle of `s_a` and FP16 directly into `s_t16`.
    //     Concurrently, the other 80 threads (`wid < 3 && lane >= 16` + `wid == 3`) emit `k16_out` decay & scale `s_k16`.
    if (wid < 3u && lane < 16u) {
        uint32_t b0 = wid * 16u;
        uint32_t u = lane;
        // Disjoint upper-triangle slots inside `s_a[48][49]`:
        //   b=0 -> [0..15][16..31], b=1 -> [0..15][32..47], b=2 -> [16..31][32..47].
        uint32_t dst_r0 = (wid == 2u) ? 16u : 0u;
        uint32_t dst_c0 = (wid == 0u) ? 16u : 32u;
        float t_col[16];
        #pragma unroll
        for (uint32_t m = 0u; m < 16u; ++m) {
            uint32_t gm = b0 + m;
            float val = 0.0f;
            if (m == u && gm < n_m) {
                val = 1.0f;
            } else if (m > u && gm < n_m) {
                float sum = 0.0f;
                for (uint32_t k = u; k < m; ++k) {
                    sum = fmaf(s_a[gm][b0 + k], t_col[k], sum);
                }
                val = -sum;
            }
            t_col[m] = val;
            s_a[dst_r0 + m][dst_c0 + u] = val;
            s_t16[gm][b0 + u] = __half_as_ushort(__float2half_rn(fminf(fmaxf(val, -65504.0f), 65504.0f)));
        }
    } else {
        uint32_t sid = (wid < 3u) ? (wid * 16u + (lane - 16u)) : (48u + lane);
        for (uint32_t idx = sid; idx < M * 64u; idx += 80u) {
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

    // 4b. Exact FP32 parallel Schur combine for the 3 off-diagonal 16x16 blocks (all 128 threads, 2 elems/thread!):
    //   P10 = A10 @ T00, P20 = A20 @ T00, P21 = A21 @ T11
    //   T10 = -(T11 @ P10), T21 = -(T22 @ P21), Q20 = T22 @ P20
    //   T20 = -(Q20 + T21 @ P10)
    // Verify: (I + A22)*T20 = -P20 - (I + A22)*(-T22*A21*T11)*P10 = -A20*T00 + A21*T11*P10 = -(A20*T00 + A21*T10).
    {
        const uint32_t c = tid & 15u;
        const uint32_t r0 = tid >> 4;
        const uint32_t r1 = r0 + 8u;

        // 4b.1: P10 = A10 @ T00, P20 = A20 @ T00, P21 = A21 @ T11 (reads s_a[A10/A20/A21] and upper s_a[T00/T11]).
        float p10_0 = 0.0f, p10_1 = 0.0f;
        float p20_0 = 0.0f, p20_1 = 0.0f;
        float p21_0 = 0.0f, p21_1 = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 16u; ++k) {
            float t00_kc = s_a[k][16u + c];
            float t11_kc = s_a[k][32u + c];
            p10_0 = fmaf(s_a[16u + r0][k], t00_kc, p10_0);
            p10_1 = fmaf(s_a[16u + r1][k], t00_kc, p10_1);
            p20_0 = fmaf(s_a[32u + r0][k], t00_kc, p20_0);
            p20_1 = fmaf(s_a[32u + r1][k], t00_kc, p20_1);
            p21_0 = fmaf(s_a[32u + r0][16u + k], t11_kc, p21_0);
            p21_1 = fmaf(s_a[32u + r1][16u + k], t11_kc, p21_1);
        }
        // Zero the 3 upper-right off-diagonal 16x16 blocks of `s_t16`.
        s_t16[r0][16u + c] = 0u; s_t16[r1][16u + c] = 0u;
        s_t16[r0][32u + c] = 0u; s_t16[r1][32u + c] = 0u;
        s_t16[16u + r0][32u + c] = 0u; s_t16[16u + r1][32u + c] = 0u;
        __syncthreads();
        s_a[16u + r0][c] = p10_0; s_a[16u + r1][c] = p10_1;
        s_a[32u + r0][c] = p20_0; s_a[32u + r1][c] = p20_1;
        s_a[32u + r0][16u + c] = p21_0; s_a[32u + r1][16u + c] = p21_1;
        __syncthreads();

        // 4b.2: T10 = -(T11 @ P10), T21 = -(T22 @ P21), Q20 = T22 @ P20.
        float t10_0 = 0.0f, t10_1 = 0.0f;
        float t21_0 = 0.0f, t21_1 = 0.0f;
        float q20_0 = 0.0f, q20_1 = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 16u; ++k) {
            float p10_kc = s_a[16u + k][c];
            float p20_kc = s_a[32u + k][c];
            float p21_kc = s_a[32u + k][16u + c];
            t10_0 = fmaf(s_a[r0][32u + k], p10_kc, t10_0);
            t10_1 = fmaf(s_a[r1][32u + k], p10_kc, t10_1);
            float t22_0 = s_a[16u + r0][32u + k];
            float t22_1 = s_a[16u + r1][32u + k];
            t21_0 = fmaf(t22_0, p21_kc, t21_0);
            t21_1 = fmaf(t22_1, p21_kc, t21_1);
            q20_0 = fmaf(t22_0, p20_kc, q20_0);
            q20_1 = fmaf(t22_1, p20_kc, q20_1);
        }
        t10_0 = -t10_0; t10_1 = -t10_1;
        t21_0 = -t21_0; t21_1 = -t21_1;
        s_t16[16u + r0][c] = __half_as_ushort(__float2half_rn(fminf(fmaxf(t10_0, -65504.0f), 65504.0f)));
        s_t16[16u + r1][c] = __half_as_ushort(__float2half_rn(fminf(fmaxf(t10_1, -65504.0f), 65504.0f)));
        s_t16[32u + r0][16u + c] = __half_as_ushort(__float2half_rn(fminf(fmaxf(t21_0, -65504.0f), 65504.0f)));
        s_t16[32u + r1][16u + c] = __half_as_ushort(__float2half_rn(fminf(fmaxf(t21_1, -65504.0f), 65504.0f)));
        __syncthreads();
        s_a[32u + r0][c] = q20_0; s_a[32u + r1][c] = q20_1;
        s_a[32u + r0][16u + c] = t21_0; s_a[32u + r1][16u + c] = t21_1;
        __syncthreads();

        // 4b.3: T20 = -(Q20 + T21 @ P10).
        float t20_0 = s_a[32u + r0][c];
        float t20_1 = s_a[32u + r1][c];
        #pragma unroll
        for (uint32_t k = 0u; k < 16u; ++k) {
            float p10_kc = s_a[16u + k][c];
            t20_0 = fmaf(s_a[32u + r0][16u + k], p10_kc, t20_0);
            t20_1 = fmaf(s_a[32u + r1][16u + k], p10_kc, t20_1);
        }
        t20_0 = -t20_0; t20_1 = -t20_1;
        s_t16[32u + r0][c] = __half_as_ushort(__float2half_rn(fminf(fmaxf(t20_0, -65504.0f), 65504.0f)));
        s_t16[32u + r1][c] = __half_as_ushort(__float2half_rn(fminf(fmaxf(t20_1, -65504.0f), 65504.0f)));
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

    // 6. Reuse `s_k16[0..47][0..63]` to stage FP16 `beta[u] * V[u, d]`, then Tensor Core `U = T @ (beta * V)` -> FP16 `u16_out`.
    for (uint32_t idx = tid; idx < M * 32u; idx += 128u) {
        uint32_t u = idx >> 5;
        uint32_t d2 = idx & 31u;
        if (u < n_m) {
            uint32_t lt = u / 3u;
            uint32_t j = u - lt * 3u;
            uint32_t t = t0 + lt;
            uint32_t hp = h * 3u + j;
            float bv = s_beta[u];
            float v0, v1;
            if constexpr (QKV_BF16) {
                const uint16_t* x = reinterpret_cast<const uint16_t*>(qkv_conv_raw) + static_cast<size_t>(t) * QKV_STRIDE + V_OFF + hp * 64u + d2 * 2u;
                uint32_t vw = __ldg(reinterpret_cast<const uint32_t*>(x));
                v0 = fminf(fmaxf(__uint_as_float((vw & 0xFFFFu) << 16) * bv, -65504.0f), 65504.0f);
                v1 = fminf(fmaxf(__uint_as_float(vw & 0xFFFF0000u) * bv, -65504.0f), 65504.0f);
            } else {
                const float* x = reinterpret_cast<const float*>(qkv_conv_raw) + static_cast<size_t>(t) * QKV_STRIDE + V_OFF + hp * 64u + d2 * 2u;
                v0 = fminf(fmaxf(__ldg(x + 0u) * bv, -65504.0f), 65504.0f);
                v1 = fminf(fmaxf(__ldg(x + 1u) * bv, -65504.0f), 65504.0f);
            }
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
                *reinterpret_cast<float2*>(u32_out + (static_cast<size_t>(t0 * 3u + m_lo) * H + h) * 64u + dc0) =
                    make_float2(d0, d1);
            }
            if (m_hi < n_m) {
                *reinterpret_cast<float2*>(u32_out + (static_cast<size_t>(t0 * 3u + m_hi) * H + h) * 64u + dc0) =
                    make_float2(d2, d3);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 3) void smalltide_nemochonk_gdp_chunk_wy_f32(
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
    nemochonk_gdp_chunk_wy_impl<false>(
        w16_out, k16_out, u32_out, q16_out, qk16_out, gc_out,
        qkv_conv, a_raw, b_raw, a_log, dt_bias, decay_lower_bound, rows
    );
}

extern "C" __global__ __launch_bounds__(128, 3) void smalltide_nemochonk_gdp_chunk_wy_bf16(
    uint16_t* __restrict__ w16_out,
    uint16_t* __restrict__ k16_out,
    float* __restrict__ u32_out,
    uint16_t* __restrict__ q16_out,
    uint16_t* __restrict__ qk16_out,
    float* __restrict__ gc_out,
    const uint16_t* __restrict__ qkv_conv_bf16,
    const float* __restrict__ a_raw,
    const float* __restrict__ b_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float decay_lower_bound,
    uint32_t rows
) {
    nemochonk_gdp_chunk_wy_impl<true>(
        w16_out, k16_out, u32_out, q16_out, qk16_out, gc_out,
        qkv_conv_bf16, a_raw, b_raw, a_log, dt_bias, decay_lower_bound, rows
    );
}

// Stage 2: Inter-chunk Tensor Core recurrence (`C = 16` tokens = `M = 48` micro-steps per chunk).
// Consumes pre-decayed `k16_in`, FP32 `u32_in` (vectorized float4 load), and precomputed `qk16_in`
// from Stage 1 (0 redundant Q@K^T, 0 K scaling, 0 `s_decay` LUT, fused `s_S` + `s_Sf16` update!).
// Grid: (8, 24, 1) = 192 CTAs (v-tile in x, head in y -> all 8 v-tiles of the same head execute
// concurrently so w16/k16/q16/qk16 share 100% L2 even on 24 MB GB10!), Block: 128 (4 warps). Static SMEM = 41.5 KB.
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

    const uint32_t v0 = blockIdx.x * 8u;
    const uint32_t h = blockIdx.y;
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

        // Reduce `D = U - sum_w s_red[w]` into `s_Dt[v][m]` (single-pass vectorized float4!) AND load `Q16[16, 128]` into `s_W[0..15]`.
        if (tid < M * 2u) {
            uint32_t m = tid >> 1;
            uint32_t v4 = (tid & 1u) * 4u;
            if (m < n_m) {
                float4 uv = __ldg(reinterpret_cast<const float4*>(
                    u32_in + (static_cast<size_t>(m0 + m) * H + h) * 64u + v0 + v4
                ));
                float ws0 = s_red[0][m][v4 + 0u] + s_red[1][m][v4 + 0u] + s_red[2][m][v4 + 0u] + s_red[3][m][v4 + 0u];
                float ws1 = s_red[0][m][v4 + 1u] + s_red[1][m][v4 + 1u] + s_red[2][m][v4 + 1u] + s_red[3][m][v4 + 1u];
                float ws2 = s_red[0][m][v4 + 2u] + s_red[1][m][v4 + 2u] + s_red[2][m][v4 + 2u] + s_red[3][m][v4 + 2u];
                float ws3 = s_red[0][m][v4 + 3u] + s_red[1][m][v4 + 3u] + s_red[2][m][v4 + 3u] + s_red[3][m][v4 + 3u];
                s_Dt[v4 + 0u][m] = __half_as_ushort(__float2half_rn(fminf(fmaxf(uv.x - ws0, -65504.0f), 65504.0f)));
                s_Dt[v4 + 1u][m] = __half_as_ushort(__float2half_rn(fminf(fmaxf(uv.y - ws1, -65504.0f), 65504.0f)));
                s_Dt[v4 + 2u][m] = __half_as_ushort(__float2half_rn(fminf(fmaxf(uv.z - ws2, -65504.0f), 65504.0f)));
                s_Dt[v4 + 3u][m] = __half_as_ushort(__float2half_rn(fminf(fmaxf(uv.w - ws3, -65504.0f), 65504.0f)));
            } else {
                s_Dt[v4 + 0u][m] = 0u;
                s_Dt[v4 + 1u][m] = 0u;
                s_Dt[v4 + 2u][m] = 0u;
                s_Dt[v4 + 3u][m] = 0u;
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

// Wave 10K-1: Single-kernel fused `gdp_chunk_wy_bf16` + `gdp_chunk_recur_f32`!
// Eliminates ALL intermediate DRAM traffic for W/K/U/Q/QK/gc and intermediate recurrent state S
// by keeping S in FP32 registers and all per-16-token-chunk scratch inside 46.75 KiB static SMEM
// (zero dynamic SMEM opt-in -> zero sm_120 carveout flush!).
// Grid: (64 / V_TILE, 24, 1), Block: N_WARPS * 32.
//   V_TILE =  8, N_WARPS = 4 -> 192 CTAs (1.02 waves on PRO 6000 188 SMs, 4 waves on GB10)
//   V_TILE = 16, N_WARPS = 4 ->  96 CTAs (2 waves on GB10, 0.51 waves on PRO 6000)
//   V_TILE = 32, N_WARPS = 8 ->  48 CTAs (1.00 wave on GB10 48 SMs)
template <int V_TILE, int N_WARPS, bool FUSE_CONV = false, bool USE_PF = (V_TILE == 32)>
__device__ __forceinline__ void nc_gdp_fused_bf16_impl(
    float* __restrict__ out,
    float* __restrict__ state_out,
    const float* __restrict__ state_in,
    const uint16_t* __restrict__ qkv_conv_bf16,
    const float* __restrict__ a_raw,
    const float* __restrict__ b_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float decay_lower_bound,
    uint32_t rows,
    float* __restrict__ conv_state_out = nullptr,
    const float* __restrict__ conv_state_in = nullptr,
    const float* __restrict__ conv_weight = nullptr
) {
    constexpr uint32_t H = 24u;
    constexpr uint32_t C = 16u;
    constexpr uint32_t M = 48u;
    constexpr uint32_t Q_DIM = H * 128u;
    constexpr uint32_t V_OFF = Q_DIM * 4u;
    constexpr uint32_t QKV_STRIDE = V_OFF + H * 3u * 64u;
    constexpr uint32_t BLOCK_SIZE = static_cast<uint32_t>(N_WARPS * 32);
    constexpr uint32_t N_TILES = static_cast<uint32_t>(V_TILE / 8);
    constexpr uint32_t U_TILES_TOTAL = 3u * N_TILES;
    constexpr uint32_t MAX_U_TILES = (U_TILES_TOTAL + static_cast<uint32_t>(N_WARPS) - 1u) / static_cast<uint32_t>(N_WARPS);
    constexpr uint32_t S_TILES_PER_WARP = (8u * N_TILES) / static_cast<uint32_t>(N_WARPS);

    const uint32_t v0 = blockIdx.x * static_cast<uint32_t>(V_TILE);
    const uint32_t h = blockIdx.y;
    if (h >= H || v0 >= 64u || rows == 0u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t_grp = lane & 3u;
    const uint32_t k_lo = t_grp << 1;
    const uint32_t k_hi = k_lo + 8u;
    const uint32_t ld_mat = (lane >> 3) & 1u;
    const uint32_t ld_row = lane & 7u;

    // Always-live static SMEM = 32,736 B.
    __shared__ uint16_t s_K16[M][136];   // 13,056 B (K_norm in Phases 1-5, scaled in-place to K_dec for Phase 7)
    __shared__ uint16_t s_W16[M][136];   // 13,056 B (cols 0..31: beta*V; cols 32..127: TC Neumann/Schur scratch; then W[48,128])
    __shared__ uint16_t s_Q16[C][136];   //  4,352 B
    __shared__ uint16_t s_QK[C][56];     //  1,792 B
    __shared__ float s_gc[C];            //     64 B
    __shared__ float s_exp_gc[C];        //     64 B
    __shared__ float s_kdec[C];          //     64 B
    __shared__ float s_beta[M];          //    192 B
    __shared__ __half2 s_bscale_h2[24];  //     96 B (packed half2 of beta[u] * exp(gc[u/3]))

    // Disjoint-lifetime union = max(15,232, 12,288) = 15,232 B.
    // Grand total static SMEM = 47,968 B (46.84 KiB) < 48 KiB (NO opt-in!).
    __shared__ union {
        struct {
            float s_a[M][49];            //  9,408 B
            uint16_t s_t16[M][50];       //  4,800 B
            float s_gdiff[C][C];         //  1,024 B
        } ab;
        struct {
            uint16_t s_Sf16[V_TILE][136]; // up to 8,704 B
            uint16_t s_Dt[V_TILE][56];    // up to 3,584 B
        } rec;
    } smem;

    // 1-warp 16x16 Tensor Core matmul helper inside s_W16 (stride 136 uint16_t, 16B aligned!).
    // Computes D[16,16] = (NEGATE ? -1 : +1) * ((ADD_PTR ? *ADD_PTR : 0) + A @ B).
    auto tc_mm16 = [&](uint16_t* dst, uint32_t dst_stride,
                       const uint16_t* a_ptr, uint32_t a_stride,
                       const uint16_t* b_ptr, uint32_t b_stride,
                       const uint16_t* add_ptr, uint32_t add_stride,
                       bool negate) {
        #pragma unroll
        for (uint32_t nt = 0u; nt < 2u; ++nt) {
            uint32_t col0 = nt * 8u;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            if (add_ptr != nullptr) {
                uint32_t c0 = col0 + t_grp * 2u;
                float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(add_ptr + g * add_stride + c0));
                float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(add_ptr + (g + 8u) * add_stride + c0));
                d0 = f0.x; d1 = f0.y; d2 = f1.x; d3 = f1.y;
            }
            #pragma unroll
            for (uint32_t dk = 0u; dk < 16u; dk += 16u) {
                uint32_t kl = dk + k_lo;
                uint32_t kh = dk + k_hi;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(a_ptr + g * a_stride + kl);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(a_ptr + (g + 8u) * a_stride + kl);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(a_ptr + g * a_stride + kh);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(a_ptr + (g + 8u) * a_stride + kh);
                uint32_t b0, b1;
                nc_ldmatrix_x2_trans(b0, b1, b_ptr + (dk + ld_mat * 8u + ld_row) * b_stride + col0);
                st_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
            }
            if (negate) { d0 = -d0; d1 = -d1; d2 = -d2; d3 = -d3; }
            uint32_t c0 = col0 + t_grp * 2u;
            *reinterpret_cast<uint32_t*>(dst + g * dst_stride + c0) =
                pack_f16x2_rn(fminf(fmaxf(d0, -65504.0f), 65504.0f), fminf(fmaxf(d1, -65504.0f), 65504.0f));
            *reinterpret_cast<uint32_t*>(dst + (g + 8u) * dst_stride + c0) =
                pack_f16x2_rn(fminf(fmaxf(d2, -65504.0f), 65504.0f), fminf(fmaxf(d3, -65504.0f), 65504.0f));
        }
    };

    // Load initial recurrent state S[h, v0..v0+V_TILE, 0..128] into FP32 registers.
    // Mapping matches m16n8k16 accumulator of `dS[k, v] = K_dec^T[128, 48] @ D[48, V_TILE]`.
    float s_reg[S_TILES_PER_WARP][4];
    #pragma unroll
    for (uint32_t t = 0u; t < S_TILES_PER_WARP; ++t) {
        uint32_t tidx = wid * S_TILES_PER_WARP + t;
        uint32_t k0 = (tidx & 7u) * 16u;
        uint32_t vn0 = (tidx >> 3) * 8u;
        uint32_t vc0 = v0 + vn0 + t_grp * 2u;
        uint32_t vc1 = vc0 + 1u;
        size_t row0 = (static_cast<size_t>(h) * 64u + vc0) * 128u;
        size_t row1 = (static_cast<size_t>(h) * 64u + vc1) * 128u;
        s_reg[t][0] = __ldg(state_in + row0 + k0 + g);
        s_reg[t][1] = __ldg(state_in + row1 + k0 + g);
        s_reg[t][2] = __ldg(state_in + row0 + k0 + g + 8u);
        s_reg[t][3] = __ldg(state_in + row1 + k0 + g + 8u);
    }

    const float log_a = expf(__ldg(a_log + h));
    const float bias = __ldg(dt_bias + h);

    // Optional causal k=4 depthwise conv1d + SiLU state (pure registers, +0 B SMEM!).
    // Per-CTA channel ownership:
    //   N_WARPS=32 (V_TILE=32): 1 Q/K slot on wid 0..15 + V on wid 16..18 (all in parallel -> 1x conv depth!)
    //   N_WARPS=16 (V_TILE=32): 1 Q/K slot/thread (wid 0..3 -> Q, 4..7 -> K0, 8..11 -> K1, 12..15 -> K2) + V[wid<3][v0+lane]
    //   N_WARPS=8  (V_TILE=32): 2 Q/K slots/thread (wid 0..3 -> Q,K1; wid 4..7 -> K0,K2) + V[wid<3][v0+lane]
    //   N_WARPS=4  (V_TILE=16/8): 4 Q/K slots/thread (Q,K0,K1,K2 at tid=0..127) + V[wid<3][v0+lane] (lane<V_TILE)
    const uint32_t c_d0 = tid & 127u;
    const uint32_t c_slot0 = (N_WARPS >= 16)
        ? ((wid < 4u) ? (h * 128u + c_d0) : (Q_DIM + (h * 3u + min((wid - 4u) >> 2, 2u)) * 128u + c_d0))
        : (N_WARPS == 8)
            ? ((wid < 4u) ? (h * 128u + c_d0) : (Q_DIM + (h * 3u + 0u) * 128u + c_d0))
            : (h * 128u + c_d0);
    const uint32_t c_slot1 = (N_WARPS == 8)
        ? ((wid < 4u) ? (Q_DIM + (h * 3u + 1u) * 128u + c_d0) : (Q_DIM + (h * 3u + 2u) * 128u + c_d0))
        : (Q_DIM + (h * 3u + 0u) * 128u + c_d0);
    const uint32_t c_slot1b = Q_DIM + (h * 3u + 1u) * 128u + c_d0;
    const uint32_t c_slot1c = Q_DIM + (h * 3u + 2u) * 128u + c_d0;
    const bool owns_qk_conv = (N_WARPS == 32) ? (wid < 16u) : true;
    const uint32_t v_wid = (N_WARPS == 32) ? (wid - 16u) : wid;
    const bool owns_v_conv = ((N_WARPS == 32) ? (wid >= 16u && wid < 19u) : (wid < 3u))
        && (lane < static_cast<uint32_t>(V_TILE));
    const uint32_t c_slot2 = V_OFF + (h * 3u + min(v_wid, 2u)) * 64u + v0 + min(lane, static_cast<uint32_t>(V_TILE - 1));
    float cs0_0 = 0.0f, cs1_0 = 0.0f, cs2_0 = 0.0f;
    float cs0_1 = 0.0f, cs1_1 = 0.0f, cs2_1 = 0.0f;
    float cs0_1b = 0.0f, cs1_1b = 0.0f, cs2_1b = 0.0f;
    float cs0_1c = 0.0f, cs1_1c = 0.0f, cs2_1c = 0.0f;
    float cs0_v = 0.0f, cs1_v = 0.0f, cs2_v = 0.0f;
    if constexpr (FUSE_CONV) {
        if (owns_qk_conv) {
            cs0_0 = __ldg(conv_state_in + 0u * QKV_STRIDE + c_slot0);
            cs1_0 = __ldg(conv_state_in + 1u * QKV_STRIDE + c_slot0);
            cs2_0 = __ldg(conv_state_in + 2u * QKV_STRIDE + c_slot0);
        }
        if constexpr (N_WARPS < 16) {
            cs0_1 = __ldg(conv_state_in + 0u * QKV_STRIDE + c_slot1);
            cs1_1 = __ldg(conv_state_in + 1u * QKV_STRIDE + c_slot1);
            cs2_1 = __ldg(conv_state_in + 2u * QKV_STRIDE + c_slot1);
        }
        if constexpr (N_WARPS == 4) {
            cs0_1b = __ldg(conv_state_in + 0u * QKV_STRIDE + c_slot1b);
            cs1_1b = __ldg(conv_state_in + 1u * QKV_STRIDE + c_slot1b);
            cs2_1b = __ldg(conv_state_in + 2u * QKV_STRIDE + c_slot1b);
            cs0_1c = __ldg(conv_state_in + 0u * QKV_STRIDE + c_slot1c);
            cs1_1c = __ldg(conv_state_in + 1u * QKV_STRIDE + c_slot1c);
            cs2_1c = __ldg(conv_state_in + 2u * QKV_STRIDE + c_slot1c);
        }
        if (owns_v_conv) {
            cs0_v = __ldg(conv_state_in + 0u * QKV_STRIDE + c_slot2);
            cs1_v = __ldg(conv_state_in + 1u * QKV_STRIDE + c_slot2);
            cs2_v = __ldg(conv_state_in + 2u * QKV_STRIDE + c_slot2);
        }
    }

    // Software-pipelined global prefetch for `V_TILE == 32` (`N_WARPS == 8`, 1 CTA/SM -> plenty of regs!).
    // Overlaps ALL chunk `ch+1` DRAM loads (`K`, `Q`, `V`, `a_raw`, `b_raw`) with `~15,000` cycles of chunk `ch` compute!
    constexpr uint32_t K_PER_WARP = (M + static_cast<uint32_t>(N_WARPS) - 1u) / static_cast<uint32_t>(N_WARPS);
    constexpr uint32_t Q_PER_WARP = (C + static_cast<uint32_t>(N_WARPS) - 1u) / static_cast<uint32_t>(N_WARPS);
    constexpr uint32_t V_PAIRS_TILE = static_cast<uint32_t>(V_TILE / 2);
    constexpr uint32_t V_PER_THR = (M * V_PAIRS_TILE + BLOCK_SIZE - 1u) / BLOCK_SIZE;

    uint2 pf_k[USE_PF ? K_PER_WARP : 1u];
    uint2 pf_q[USE_PF ? Q_PER_WARP : 1u];
    uint32_t pf_v[USE_PF ? V_PER_THR : 1u];
    float pf_b[USE_PF ? K_PER_WARP : 1u];
    float pf_a = 0.0f;

    auto issue_prefetch = [&](uint32_t pf_ch) {
        const uint32_t pt0 = pf_ch * C;
        const uint32_t pn_tok = min(C, rows - pt0);
        const uint32_t pn_m = pn_tok * 3u;
        if (wid == 0u && lane < C) {
            pf_a = (lane < pn_tok) ? __ldg(a_raw + (static_cast<size_t>(pt0 + lane) * H + h)) : 0.0f;
        }
        #pragma unroll
        for (uint32_t ki = 0u; ki < K_PER_WARP; ++ki) {
            uint32_t m = wid + ki * static_cast<uint32_t>(N_WARPS);
            if (m < pn_m) {
                uint32_t lt = m / 3u;
                uint32_t j = m - lt * 3u;
                uint32_t t = pt0 + lt;
                uint32_t hp = h * 3u + j;
                const uint16_t* x = qkv_conv_bf16 + static_cast<size_t>(t) * QKV_STRIDE + Q_DIM;
                pf_k[ki] = __ldg(reinterpret_cast<const uint2*>(x) + hp * 32u + lane);
                if (lane == 0u) pf_b[ki] = __ldg(b_raw + static_cast<size_t>(t) * (H * 3u) + hp);
            } else {
                pf_k[ki] = make_uint2(0u, 0u);
                if (lane == 0u) pf_b[ki] = 0.0f;
            }
        }
        #pragma unroll
        for (uint32_t qi = 0u; qi < Q_PER_WARP; ++qi) {
            uint32_t lt = wid + qi * static_cast<uint32_t>(N_WARPS);
            if (lt < pn_tok) {
                uint32_t t = pt0 + lt;
                const uint16_t* x = qkv_conv_bf16 + static_cast<size_t>(t) * QKV_STRIDE;
                pf_q[qi] = __ldg(reinterpret_cast<const uint2*>(x) + h * 32u + lane);
            } else {
                pf_q[qi] = make_uint2(0u, 0u);
            }
        }
        #pragma unroll
        for (uint32_t vi = 0u; vi < V_PER_THR; ++vi) {
            uint32_t idx = tid + vi * BLOCK_SIZE;
            if (idx < M * V_PAIRS_TILE) {
                uint32_t u = idx / V_PAIRS_TILE;
                uint32_t d2 = idx - u * V_PAIRS_TILE;
                if (u < pn_m) {
                    uint32_t lt = u / 3u;
                    uint32_t j = u - lt * 3u;
                    uint32_t t = pt0 + lt;
                    uint32_t hp = h * 3u + j;
                    const uint16_t* x = qkv_conv_bf16 + static_cast<size_t>(t) * QKV_STRIDE + V_OFF + hp * 64u + v0 + d2 * 2u;
                    pf_v[vi] = __ldg(reinterpret_cast<const uint32_t*>(x));
                } else {
                    pf_v[vi] = 0u;
                }
            }
        }
    };

    const uint32_t n_chunks = (rows + C - 1u) / C;
    if constexpr (USE_PF) {
        issue_prefetch(0u);
    }
    for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
        const uint32_t t0 = ch * C;
        const uint32_t n_tok = min(C, rows - t0);
        const uint32_t n_m = n_tok * 3u;

        if constexpr (USE_PF) {
            // 1a. Parallel warp-0 inclusive prefix sum of log-decay `g_tok[0..n_tok]` from prefetched `pf_a`.
            if (wid == 0u && lane < C) {
                float g_val = 0.0f;
                if (lane < n_tok) {
                    float a = pf_a + bias;
                    float sp = (a > 20.0f) ? a : log1pf(__expf(a));
                    g_val = fmaxf(-log_a * sp, decay_lower_bound);
                }
                float acc = g_val;
                #pragma unroll
                for (int off = 1; off < 16; off <<= 1) {
                    float n = __shfl_up_sync(0x0000FFFFu, acc, off);
                    if (lane >= static_cast<uint32_t>(off)) acc += n;
                }
                float gc_last = __shfl_sync(0x0000FFFFu, acc, n_tok - 1u);
                s_gc[lane] = acc;
                s_exp_gc[lane] = (lane < n_tok) ? __expf(acc) : 0.0f;
                s_kdec[lane] = (lane < n_tok) ? __expf(gc_last - acc) : 0.0f;
            }
            // 1b. Consume prefetched `pf_k`, `pf_b`, `pf_q`, `pf_v`!
            if constexpr (FUSE_CONV) {
                #pragma unroll
                for (uint32_t ki = 0u; ki < K_PER_WARP; ++ki) {
                    uint32_t m = wid + ki * static_cast<uint32_t>(N_WARPS);
                    if (m < M) {
                        reinterpret_cast<uint2*>(s_K16[m])[lane] = (m < n_m) ? pf_k[ki] : make_uint2(0u, 0u);
                        if (lane == 0u) s_beta[m] = (m < n_m) ? (1.0f / (1.0f + __expf(-pf_b[ki]))) : 0.0f;
                    }
                }
                #pragma unroll
                for (uint32_t qi = 0u; qi < Q_PER_WARP; ++qi) {
                    uint32_t lt = wid + qi * static_cast<uint32_t>(N_WARPS);
                    if (lt < C) {
                        reinterpret_cast<uint2*>(s_Q16[lt])[lane] = (lt < n_tok) ? pf_q[qi] : make_uint2(0u, 0u);
                    }
                }
                #pragma unroll
                for (uint32_t vi = 0u; vi < V_PER_THR; ++vi) {
                    uint32_t idx = tid + vi * BLOCK_SIZE;
                    if (idx < M * V_PAIRS_TILE) {
                        uint32_t u = idx / V_PAIRS_TILE;
                        uint32_t d2 = idx - u * V_PAIRS_TILE;
                        *reinterpret_cast<uint32_t*>(&s_W16[u][d2 * 2u]) = pf_v[vi];
                    }
                }
            } else {
                #pragma unroll
                for (uint32_t ki = 0u; ki < K_PER_WARP; ++ki) {
                    uint32_t m = wid + ki * static_cast<uint32_t>(N_WARPS);
                    if (m < n_m) {
                        float4 kv = decode_bf16x4(pf_k[ki]);
                        float inv = rsqrtf(nc_gdp_dot(kv, kv) + 1e-6f);
                        kv.x *= inv; kv.y *= inv; kv.z *= inv; kv.w *= inv;
                        reinterpret_cast<uint2*>(s_K16[m])[lane] = make_uint2(
                            pack_f16x2_rn(kv.x, kv.y),
                            pack_f16x2_rn(kv.z, kv.w)
                        );
                        if (lane == 0u) s_beta[m] = 1.0f / (1.0f + __expf(-pf_b[ki]));
                    } else {
                        reinterpret_cast<uint2*>(s_K16[m])[lane] = make_uint2(0u, 0u);
                        if (lane == 0u) s_beta[m] = 0.0f;
                    }
                }
                #pragma unroll
                for (uint32_t qi = 0u; qi < Q_PER_WARP; ++qi) {
                    uint32_t lt = wid + qi * static_cast<uint32_t>(N_WARPS);
                    if (lt < n_tok) {
                        float4 qv = decode_bf16x4(pf_q[qi]);
                        float inv = rsqrtf(nc_gdp_dot(qv, qv) + 1e-6f) * 0.08838834764831845f;
                        qv.x *= inv; qv.y *= inv; qv.z *= inv; qv.w *= inv;
                        reinterpret_cast<uint2*>(s_Q16[lt])[lane] = make_uint2(
                            pack_f16x2_rn(qv.x, qv.y),
                            pack_f16x2_rn(qv.z, qv.w)
                        );
                    } else {
                        reinterpret_cast<uint2*>(s_Q16[lt])[lane] = make_uint2(0u, 0u);
                    }
                }
                #pragma unroll
                for (uint32_t vi = 0u; vi < V_PER_THR; ++vi) {
                    uint32_t idx = tid + vi * BLOCK_SIZE;
                    if (idx < M * V_PAIRS_TILE) {
                        uint32_t u = idx / V_PAIRS_TILE;
                        uint32_t d2 = idx - u * V_PAIRS_TILE;
                        *reinterpret_cast<uint32_t*>(&s_W16[u][d2 * 2u]) = pf_v[vi];
                    }
                }
            }
            // Issue chunk `ch + 1` global prefetch RIGHT NOW so DRAM latency overlaps Phases 1c..7!
            if (ch + 1u < n_chunks) {
                issue_prefetch(ch + 1u);
            }
        } else {
            // 1a. Parallel warp-0 inclusive prefix sum of log-decay `g_tok[0..n_tok]`.
            if (wid == 0u && lane < C) {
                float g_val = 0.0f;
                if (lane < n_tok) {
                    float a = __ldg(a_raw + (static_cast<size_t>(t0 + lane) * H + h)) + bias;
                    float sp = (a > 20.0f) ? a : log1pf(__expf(a));
                    g_val = fmaxf(-log_a * sp, decay_lower_bound);
                }
                float acc = g_val;
                #pragma unroll
                for (int off = 1; off < 16; off <<= 1) {
                    float n = __shfl_up_sync(0x0000FFFFu, acc, off);
                    if (lane >= static_cast<uint32_t>(off)) acc += n;
                }
                float gc_last = __shfl_sync(0x0000FFFFu, acc, n_tok - 1u);
                s_gc[lane] = acc;
                s_exp_gc[lane] = (lane < n_tok) ? __expf(acc) : 0.0f;
                s_kdec[lane] = (lane < n_tok) ? __expf(gc_last - acc) : 0.0f;
            }
            // 1b. Load 48 keys (`s_K16`), 48 betas (`s_beta`), 16 queries (`s_Q16`), AND prefetch V.
            for (uint32_t m = wid; m < M; m += static_cast<uint32_t>(N_WARPS)) {
                if (m < n_m) {
                    uint32_t lt = m / 3u;
                    uint32_t j = m - lt * 3u;
                    uint32_t t = t0 + lt;
                    uint32_t hp = h * 3u + j;
                    const uint16_t* x = qkv_conv_bf16 + static_cast<size_t>(t) * QKV_STRIDE + Q_DIM;
                    uint2 kraw = __ldg(reinterpret_cast<const uint2*>(x) + hp * 32u + lane);
                    if constexpr (FUSE_CONV) {
                        reinterpret_cast<uint2*>(s_K16[m])[lane] = kraw;
                    } else {
                        float4 kv = decode_bf16x4(kraw);
                        float inv = rsqrtf(nc_gdp_dot(kv, kv) + 1e-6f);
                        kv.x *= inv; kv.y *= inv; kv.z *= inv; kv.w *= inv;
                        reinterpret_cast<uint2*>(s_K16[m])[lane] = make_uint2(
                            pack_f16x2_rn(kv.x, kv.y),
                            pack_f16x2_rn(kv.z, kv.w)
                        );
                    }
                    if (lane == 0u) {
                        float bv = __ldg(b_raw + static_cast<size_t>(t) * (H * 3u) + hp);
                        s_beta[m] = 1.0f / (1.0f + __expf(-bv));
                    }
                } else {
                    reinterpret_cast<uint2*>(s_K16[m])[lane] = make_uint2(0u, 0u);
                    if (lane == 0u) s_beta[m] = 0.0f;
                }
            }
            for (uint32_t lt = wid; lt < C; lt += static_cast<uint32_t>(N_WARPS)) {
                if (lt < n_tok) {
                    uint32_t t = t0 + lt;
                    const uint16_t* x = qkv_conv_bf16 + static_cast<size_t>(t) * QKV_STRIDE;
                    uint2 qraw = __ldg(reinterpret_cast<const uint2*>(x) + h * 32u + lane);
                    if constexpr (FUSE_CONV) {
                        reinterpret_cast<uint2*>(s_Q16[lt])[lane] = qraw;
                    } else {
                        float4 qv = decode_bf16x4(qraw);
                        float inv = rsqrtf(nc_gdp_dot(qv, qv) + 1e-6f) * 0.08838834764831845f;
                        qv.x *= inv; qv.y *= inv; qv.z *= inv; qv.w *= inv;
                        reinterpret_cast<uint2*>(s_Q16[lt])[lane] = make_uint2(
                            pack_f16x2_rn(qv.x, qv.y),
                            pack_f16x2_rn(qv.z, qv.w)
                        );
                    }
                } else {
                    reinterpret_cast<uint2*>(s_Q16[lt])[lane] = make_uint2(0u, 0u);
                }
            }
            for (uint32_t idx = tid; idx < M * V_PAIRS_TILE; idx += BLOCK_SIZE) {
                uint32_t u = idx / V_PAIRS_TILE;
                uint32_t d2 = idx - u * V_PAIRS_TILE;
                if (u < n_m) {
                    uint32_t lt = u / 3u;
                    uint32_t j = u - lt * 3u;
                    uint32_t t = t0 + lt;
                    uint32_t hp = h * 3u + j;
                    const uint16_t* x = qkv_conv_bf16 + static_cast<size_t>(t) * QKV_STRIDE + V_OFF + hp * 64u + v0 + d2 * 2u;
                    *reinterpret_cast<uint32_t*>(&s_W16[u][d2 * 2u]) = __ldg(reinterpret_cast<const uint32_t*>(x));
                } else {
                    *reinterpret_cast<uint32_t*>(&s_W16[u][d2 * 2u]) = 0u;
                }
            }
        }
        __syncthreads();

        // 1c. Precompute 16x16 `s_gdiff[r][c]` LUT, pack `s_bscale_h2[24]`, and:
        //     - FUSE_CONV=true: run causal k=4 depthwise conv1d + SiLU in-place on SMEM (scaling V -> FP16 beta*V directly),
        //       then L2-normalize convolved BF16 Q/K -> FP16 in-place.
        //     - FUSE_CONV=false: scale prefetched BF16 `V` -> FP16 `beta*V`.
        if (tid < 128u) {
            uint32_t c = tid & 15u;
            uint32_t r0 = tid >> 4;
            uint32_t r1 = r0 + 8u;
            smem.ab.s_gdiff[r0][c] = (c <= r0) ? __expf(s_gc[r0] - s_gc[c]) : 0.0f;
            smem.ab.s_gdiff[r1][c] = (c <= r1) ? __expf(s_gc[r1] - s_gc[c]) : 0.0f;
        }
        if (tid < 24u) {
            uint32_t u0 = tid * 2u;
            uint32_t u1 = u0 + 1u;
            s_bscale_h2[tid] = __floats2half2_rn(
                s_beta[u0] * s_exp_gc[u0 / 3u],
                s_beta[u1] * s_exp_gc[u1 / 3u]
            );
        }
        if constexpr (FUSE_CONV) {
            auto fast_silu = [](float y) -> float {
                float denom = 1.0f + __expf(-y);
                float inv;
                asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(denom));
                return y * inv;
            };
            auto conv_silu_bf16 = [&](float x, float s0, float s1, float s2, float4 w) -> uint16_t {
                float y = fmaf(s0, w.x, fmaf(s1, w.y, fmaf(s2, w.z, x * w.w)));
                return f32_to_bf16_rne(fast_silu(y));
            };
            auto conv_row_u16 = [&](uint16_t* base, uint32_t row_stride, uint32_t col,
                                    float& s0, float& s1, float& s2, float4 w) {
                uint32_t lt = 0u;
                for (; lt + 4u <= n_tok; lt += 4u) {
                    float x0 = __uint_as_float(static_cast<uint32_t>(base[(lt + 0u) * row_stride + col]) << 16);
                    float x1 = __uint_as_float(static_cast<uint32_t>(base[(lt + 1u) * row_stride + col]) << 16);
                    float x2 = __uint_as_float(static_cast<uint32_t>(base[(lt + 2u) * row_stride + col]) << 16);
                    float x3 = __uint_as_float(static_cast<uint32_t>(base[(lt + 3u) * row_stride + col]) << 16);
                    float y0 = fmaf(s0, w.x, fmaf(s1, w.y, fmaf(s2, w.z, x0 * w.w)));
                    float y1 = fmaf(s1, w.x, fmaf(s2, w.y, fmaf(x0, w.z, x1 * w.w)));
                    float y2 = fmaf(s2, w.x, fmaf(x0, w.y, fmaf(x1, w.z, x2 * w.w)));
                    float y3 = fmaf(x0, w.x, fmaf(x1, w.y, fmaf(x2, w.z, x3 * w.w)));
                    float e0 = 1.0f + __expf(-y0);
                    float e1 = 1.0f + __expf(-y1);
                    float e2 = 1.0f + __expf(-y2);
                    float e3 = 1.0f + __expf(-y3);
                    float r0, r1, r2, r3;
                    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r0) : "f"(e0));
                    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r1) : "f"(e1));
                    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r2) : "f"(e2));
                    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r3) : "f"(e3));
                    base[(lt + 0u) * row_stride + col] = f32_to_bf16_rne(y0 * r0);
                    base[(lt + 1u) * row_stride + col] = f32_to_bf16_rne(y1 * r1);
                    base[(lt + 2u) * row_stride + col] = f32_to_bf16_rne(y2 * r2);
                    base[(lt + 3u) * row_stride + col] = f32_to_bf16_rne(y3 * r3);
                    s0 = x1; s1 = x2; s2 = x3;
                }
                for (; lt < n_tok; ++lt) {
                    float xv = __uint_as_float(static_cast<uint32_t>(base[lt * row_stride + col]) << 16);
                    base[lt * row_stride + col] = conv_silu_bf16(xv, s0, s1, s2, w);
                    s0 = s1; s1 = s2; s2 = xv;
                }
            };
            if constexpr (N_WARPS >= 16) {
                if (owns_qk_conv) {
                    const float4 w0 = __ldg(reinterpret_cast<const float4*>(conv_weight) + c_slot0);
                    if (wid < 4u) {
                        conv_row_u16(&s_Q16[0][0], 136u, c_d0, cs0_0, cs1_0, cs2_0, w0);
                    } else {
                        conv_row_u16(&s_K16[(wid - 4u) >> 2][0], 3u * 136u, c_d0, cs0_0, cs1_0, cs2_0, w0);
                    }
                }
            } else if constexpr (N_WARPS == 8) {
                {
                    const float4 w0 = __ldg(reinterpret_cast<const float4*>(conv_weight) + c_slot0);
                    if (wid < 4u) {
                        conv_row_u16(&s_Q16[0][0], 136u, c_d0, cs0_0, cs1_0, cs2_0, w0);
                    } else {
                        conv_row_u16(&s_K16[0][0], 3u * 136u, c_d0, cs0_0, cs1_0, cs2_0, w0);
                    }
                }
                {
                    const float4 w1 = __ldg(reinterpret_cast<const float4*>(conv_weight) + c_slot1);
                    const uint32_t j1 = (wid < 4u) ? 1u : 2u;
                    conv_row_u16(&s_K16[j1][0], 3u * 136u, c_d0, cs0_1, cs1_1, cs2_1, w1);
                }
            } else {
                conv_row_u16(&s_Q16[0][0], 136u, c_d0, cs0_0, cs1_0, cs2_0, __ldg(reinterpret_cast<const float4*>(conv_weight) + c_slot0));
                conv_row_u16(&s_K16[0][0], 3u * 136u, c_d0, cs0_1, cs1_1, cs2_1, __ldg(reinterpret_cast<const float4*>(conv_weight) + c_slot1));
                conv_row_u16(&s_K16[1][0], 3u * 136u, c_d0, cs0_1b, cs1_1b, cs2_1b, __ldg(reinterpret_cast<const float4*>(conv_weight) + c_slot1b));
                conv_row_u16(&s_K16[2][0], 3u * 136u, c_d0, cs0_1c, cs1_1c, cs2_1c, __ldg(reinterpret_cast<const float4*>(conv_weight) + c_slot1c));
            }
            if (owns_v_conv) {
                const float4 wv = __ldg(reinterpret_cast<const float4*>(conv_weight) + c_slot2);
                uint32_t lt = 0u;
                for (; lt + 4u <= n_tok; lt += 4u) {
                    uint32_t u0 = (lt + 0u) * 3u + v_wid;
                    uint32_t u1 = (lt + 1u) * 3u + v_wid;
                    uint32_t u2 = (lt + 2u) * 3u + v_wid;
                    uint32_t u3 = (lt + 3u) * 3u + v_wid;
                    float x0 = __uint_as_float(static_cast<uint32_t>(s_W16[u0][lane]) << 16);
                    float x1 = __uint_as_float(static_cast<uint32_t>(s_W16[u1][lane]) << 16);
                    float x2 = __uint_as_float(static_cast<uint32_t>(s_W16[u2][lane]) << 16);
                    float x3 = __uint_as_float(static_cast<uint32_t>(s_W16[u3][lane]) << 16);
                    float z0 = fmaf(cs0_v, wv.x, fmaf(cs1_v, wv.y, fmaf(cs2_v, wv.z, x0 * wv.w)));
                    float z1 = fmaf(cs1_v, wv.x, fmaf(cs2_v, wv.y, fmaf(x0, wv.z, x1 * wv.w)));
                    float z2 = fmaf(cs2_v, wv.x, fmaf(x0, wv.y, fmaf(x1, wv.z, x2 * wv.w)));
                    float z3 = fmaf(x0, wv.x, fmaf(x1, wv.y, fmaf(x2, wv.z, x3 * wv.w)));
                    float e0 = 1.0f + __expf(-z0);
                    float e1 = 1.0f + __expf(-z1);
                    float e2 = 1.0f + __expf(-z2);
                    float e3 = 1.0f + __expf(-z3);
                    float r0, r1, r2, r3;
                    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r0) : "f"(e0));
                    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r1) : "f"(e1));
                    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r2) : "f"(e2));
                    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r3) : "f"(e3));
                    float y0 = __uint_as_float(static_cast<uint32_t>(f32_to_bf16_rne(z0 * r0)) << 16);
                    float y1 = __uint_as_float(static_cast<uint32_t>(f32_to_bf16_rne(z1 * r1)) << 16);
                    float y2 = __uint_as_float(static_cast<uint32_t>(f32_to_bf16_rne(z2 * r2)) << 16);
                    float y3 = __uint_as_float(static_cast<uint32_t>(f32_to_bf16_rne(z3 * r3)) << 16);
                    s_W16[u0][lane] = __half_as_ushort(__float2half_rn(fminf(fmaxf(y0 * s_beta[u0], -65504.0f), 65504.0f)));
                    s_W16[u1][lane] = __half_as_ushort(__float2half_rn(fminf(fmaxf(y1 * s_beta[u1], -65504.0f), 65504.0f)));
                    s_W16[u2][lane] = __half_as_ushort(__float2half_rn(fminf(fmaxf(y2 * s_beta[u2], -65504.0f), 65504.0f)));
                    s_W16[u3][lane] = __half_as_ushort(__float2half_rn(fminf(fmaxf(y3 * s_beta[u3], -65504.0f), 65504.0f)));
                    cs0_v = x1; cs1_v = x2; cs2_v = x3;
                }
                for (; lt < n_tok; ++lt) {
                    uint32_t u = lt * 3u + v_wid;
                    float xv = __uint_as_float(static_cast<uint32_t>(s_W16[u][lane]) << 16);
                    float yc = __uint_as_float(static_cast<uint32_t>(conv_silu_bf16(xv, cs0_v, cs1_v, cs2_v, wv)) << 16);
                    s_W16[u][lane] = __half_as_ushort(__float2half_rn(fminf(fmaxf(yc * s_beta[u], -65504.0f), 65504.0f)));
                    cs0_v = cs1_v; cs1_v = cs2_v; cs2_v = xv;
                }
            }
            __syncthreads();
            #pragma unroll
            for (uint32_t ki = 0u; ki < K_PER_WARP; ++ki) {
                uint32_t m = wid + ki * static_cast<uint32_t>(N_WARPS);
                if (m < n_m) {
                    float4 kv = decode_bf16x4(reinterpret_cast<const uint2*>(s_K16[m])[lane]);
                    float inv = rsqrtf(nc_gdp_dot(kv, kv) + 1e-6f);
                    kv.x *= inv; kv.y *= inv; kv.z *= inv; kv.w *= inv;
                    reinterpret_cast<uint2*>(s_K16[m])[lane] = make_uint2(
                        pack_f16x2_rn(kv.x, kv.y),
                        pack_f16x2_rn(kv.z, kv.w)
                    );
                }
            }
            #pragma unroll
            for (uint32_t qi = 0u; qi < Q_PER_WARP; ++qi) {
                uint32_t lt = wid + qi * static_cast<uint32_t>(N_WARPS);
                if (lt < n_tok) {
                    float4 qv = decode_bf16x4(reinterpret_cast<const uint2*>(s_Q16[lt])[lane]);
                    float inv = rsqrtf(nc_gdp_dot(qv, qv) + 1e-6f) * 0.08838834764831845f;
                    qv.x *= inv; qv.y *= inv; qv.z *= inv; qv.w *= inv;
                    reinterpret_cast<uint2*>(s_Q16[lt])[lane] = make_uint2(
                        pack_f16x2_rn(qv.x, qv.y),
                        pack_f16x2_rn(qv.z, qv.w)
                    );
                }
            }
        } else {
            for (uint32_t idx = tid; idx < M * V_PAIRS_TILE; idx += BLOCK_SIZE) {
                uint32_t u = idx / V_PAIRS_TILE;
                uint32_t d2 = idx - u * V_PAIRS_TILE;
                if (u < n_m) {
                    uint32_t vw = *reinterpret_cast<const uint32_t*>(&s_W16[u][d2 * 2u]);
                    float bv = s_beta[u];
                    float v_lo = fminf(fmaxf(__uint_as_float((vw & 0xFFFFu) << 16) * bv, -65504.0f), 65504.0f);
                    float v_hi = fminf(fmaxf(__uint_as_float(vw & 0xFFFF0000u) * bv, -65504.0f), 65504.0f);
                    *reinterpret_cast<uint32_t*>(&s_W16[u][d2 * 2u]) = pack_f16x2_rn(v_lo, v_hi);
                }
            }
        }
        __syncthreads();

        // 2a. Tensor Core `A[48, 48] = tril(beta * exp(gc_m - gc_u) * (K @ K^T))`.
        for (uint32_t tile = wid; tile < 18u; tile += static_cast<uint32_t>(N_WARPS)) {
            uint32_t mt = tile / 6u;
            uint32_t nt = tile - mt * 6u;
            uint32_t m_lo = mt * 16u + g;
            uint32_t m_hi = m_lo + 8u;
            uint32_t u0 = nt * 8u;
            if (mt * 16u + 15u <= u0) {
                uint32_t u_c0 = u0 + t_grp * 2u;
                smem.ab.s_a[m_lo][u_c0] = 0.0f; smem.ab.s_a[m_lo][u_c0 + 1u] = 0.0f;
                smem.ab.s_a[m_hi][u_c0] = 0.0f; smem.ab.s_a[m_hi][u_c0 + 1u] = 0.0f;
                continue;
            }
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (uint32_t dk = 0u; dk < 128u; dk += 16u) {
                uint32_t kl = dk + k_lo;
                uint32_t kh = dk + k_hi;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_K16[m_lo][kl]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_K16[m_hi][kl]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_K16[m_lo][kh]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_K16[m_hi][kh]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_K16[u0 + g][kl]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_K16[u0 + g][kh]);
                st_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
            }
            uint32_t u_c0 = u0 + t_grp * 2u;
            uint32_t u_c1 = u_c0 + 1u;
            uint32_t mt_lo = m_lo / 3u, mt_hi = m_hi / 3u;
            uint32_t ut0 = u_c0 / 3u, ut1 = u_c1 / 3u;
            float bm_lo = s_beta[m_lo];
            float bm_hi = s_beta[m_hi];
            smem.ab.s_a[m_lo][u_c0] = (m_lo < n_m && u_c0 < m_lo) ? (bm_lo * smem.ab.s_gdiff[mt_lo][ut0] * d0) : 0.0f;
            smem.ab.s_a[m_lo][u_c1] = (m_lo < n_m && u_c1 < m_lo) ? (bm_lo * smem.ab.s_gdiff[mt_lo][ut1] * d1) : 0.0f;
            smem.ab.s_a[m_hi][u_c0] = (m_hi < n_m && u_c0 < m_hi) ? (bm_hi * smem.ab.s_gdiff[mt_hi][ut0] * d2) : 0.0f;
            smem.ab.s_a[m_hi][u_c1] = (m_hi < n_m && u_c1 < m_hi) ? (bm_hi * smem.ab.s_gdiff[mt_hi][ut1] * d3) : 0.0f;
        }

        // 2b. Tensor Core `QK[16, 48] = mask(Q[16, 128] @ K^T[128, 48] * exp(gc_t - gc_u))` -> `s_QK`.
        for (uint32_t nt = wid; nt < 6u; nt += static_cast<uint32_t>(N_WARPS)) {
            uint32_t u0 = nt * 8u;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (uint32_t dk = 0u; dk < 128u; dk += 16u) {
                uint32_t kl = dk + k_lo;
                uint32_t kh = dk + k_hi;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q16[g][kl]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Q16[g + 8u][kl]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q16[g][kh]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Q16[g + 8u][kh]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_K16[u0 + g][kl]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_K16[u0 + g][kh]);
                st_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
            }
            uint32_t u_c0 = u0 + t_grp * 2u;
            uint32_t u_c1 = u_c0 + 1u;
            uint32_t ut0 = u_c0 / 3u;
            uint32_t ut1 = u_c1 / 3u;
            float v00 = (g < n_tok && u_c0 <= g * 3u + 2u && u_c0 < n_m) ? (d0 * smem.ab.s_gdiff[g][ut0]) : 0.0f;
            float v01 = (g < n_tok && u_c1 <= g * 3u + 2u && u_c1 < n_m) ? (d1 * smem.ab.s_gdiff[g][ut1]) : 0.0f;
            *reinterpret_cast<uint32_t*>(&s_QK[g][u_c0]) =
                pack_f16x2_rn(fminf(fmaxf(v00, -65504.0f), 65504.0f), fminf(fmaxf(v01, -65504.0f), 65504.0f));
            float v10 = (g + 8u < n_tok && u_c0 <= (g + 8u) * 3u + 2u && u_c0 < n_m) ? (d2 * smem.ab.s_gdiff[g + 8u][ut0]) : 0.0f;
            float v11 = (g + 8u < n_tok && u_c1 <= (g + 8u) * 3u + 2u && u_c1 < n_m) ? (d3 * smem.ab.s_gdiff[g + 8u][ut1]) : 0.0f;
            *reinterpret_cast<uint32_t*>(&s_QK[g + 8u][u_c0]) =
                pack_f16x2_rn(fminf(fmaxf(v10, -65504.0f), 65504.0f), fminf(fmaxf(v11, -65504.0f), 65504.0f));
        }
        __syncthreads();

        // 3a. 3-block parallel Tensor Core Neumann doubling `Tbb = (I + L)^{-1} = (I-L)(I+L^2)(I+L^4)(I+L^8)`!
        //     Uses 1 warp per diagonal 16x16 block (wid = 0,1,2) with `__syncwarp()` ONLY (0 CTA barriers!).
        //     Scratch lives inside unused columns 32..127 of `s_W16` (stride 136 uint16_t, 16B aligned).
        //     Concurrently, warp 3 packs off-diagonal A10/A20/A21 into FP16 at s_W16[0..47][80..95] and zeroes upper s_t16.
        if (wid < 3u) {
            const uint32_t b0 = wid * 16u;
            uint16_t* s_M0 = &s_W16[b0][32];
            uint16_t* s_L0 = &s_W16[b0][48];
            uint16_t* s_L1 = &s_W16[b0][64];
            uint16_t* s_M1 = &s_W16[b0][96];
            uint16_t* s_Tb = &s_W16[b0][112];
            // Load strictly lower-triangular L and M1 = I - L (each lane loads 8 elements!).
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                uint32_t idx = lane + e * 32u;
                uint32_t r = idx >> 4;
                uint32_t c = idx & 15u;
                uint32_t gm = b0 + r;
                float lv = (r > c && gm < n_m) ? smem.ab.s_a[gm][b0 + c] : 0.0f;
                float mv = (r == c && gm < n_m) ? 1.0f : ((r > c && gm < n_m) ? -lv : 0.0f);
                s_L0[r * 136u + c] = __half_as_ushort(__float2half_rn(fminf(fmaxf(lv, -65504.0f), 65504.0f)));
                s_M0[r * 136u + c] = __half_as_ushort(__float2half_rn(fminf(fmaxf(mv, -65504.0f), 65504.0f)));
            }
            __syncwarp();
            // L2 = L @ L
            tc_mm16(s_L1, 136u, s_L0, 136u, s_L0, 136u, nullptr, 0u, false);
            __syncwarp();
            // M2 = M1 + M1 @ L2,  L4 = L2 @ L2
            tc_mm16(s_M1, 136u, s_M0, 136u, s_L1, 136u, s_M0, 136u, false);
            tc_mm16(s_L0, 136u, s_L1, 136u, s_L1, 136u, nullptr, 0u, false);
            __syncwarp();
            // M4 = M2 + M2 @ L4,  L8 = L4 @ L4
            tc_mm16(s_M0, 136u, s_M1, 136u, s_L0, 136u, s_M1, 136u, false);
            tc_mm16(s_L1, 136u, s_L0, 136u, s_L0, 136u, nullptr, 0u, false);
            __syncwarp();
            // T = M4 + M4 @ L8 -> s_Tb (16B aligned for Schur TC!) AND s_t16[b0..][b0..]
            tc_mm16(s_Tb, 136u, s_M0, 136u, s_L1, 136u, s_M0, 136u, false);
            __syncwarp();
            #pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) {
                uint32_t idx = lane + e * 32u;
                uint32_t r = idx >> 3;
                uint32_t c2 = (idx & 7u) * 2u;
                *reinterpret_cast<uint32_t*>(&smem.ab.s_t16[b0 + r][b0 + c2]) =
                    *reinterpret_cast<const uint32_t*>(&s_Tb[r * 136u + c2]);
            }
        } else if (wid == 3u) {
            // Pack A10, A20, A21 into FP16 at s_W16[0..47][80..95] and zero the 3 upper off-diag blocks of s_t16.
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                uint32_t idx = lane + e * 32u;
                uint32_t r = idx >> 4;
                uint32_t c = idx & 15u;
                s_W16[r][80u + c]       = __half_as_ushort(__float2half_rn(fminf(fmaxf(smem.ab.s_a[16u + r][c], -65504.0f), 65504.0f)));
                s_W16[16u + r][80u + c] = __half_as_ushort(__float2half_rn(fminf(fmaxf(smem.ab.s_a[32u + r][c], -65504.0f), 65504.0f)));
                s_W16[32u + r][80u + c] = __half_as_ushort(__float2half_rn(fminf(fmaxf(smem.ab.s_a[32u + r][16u + c], -65504.0f), 65504.0f)));
                smem.ab.s_t16[r][16u + c] = 0u;
                smem.ab.s_t16[r][32u + c] = 0u;
                smem.ab.s_t16[16u + r][32u + c] = 0u;
            }
        }
        __syncthreads();

        // 3b. Tensor Core Schur combine for the 3 off-diagonal 16x16 blocks (only 3 MMAs total!).
        // 3b.1: P10 = A10 @ T00, P20 = A20 @ T00, P21 = A21 @ T11 -> s_W16[0..47][96..111]
        if (wid < 3u) {
            const uint16_t* a_blk = &s_W16[wid * 16u][80];
            const uint16_t* t_blk = &s_W16[(wid == 2u ? 16u : 0u)][112];
            uint16_t* p_dst = &s_W16[wid * 16u][96];
            tc_mm16(p_dst, 136u, a_blk, 136u, t_blk, 136u, nullptr, 0u, false);
        }
        __syncthreads();
        // 3b.2: T10 = -(T11 @ P10), T21 = -(T22 @ P21), Q20 = T22 @ P20
        if (wid == 0u) {
            tc_mm16(&smem.ab.s_t16[16][0], 50u, &s_W16[16][112], 136u, &s_W16[0][96], 136u, nullptr, 0u, true);
        } else if (wid == 1u) {
            tc_mm16(&s_W16[32][80], 136u, &s_W16[32][112], 136u, &s_W16[32][96], 136u, nullptr, 0u, true);
            __syncwarp();
            #pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) {
                uint32_t idx = lane + e * 32u;
                uint32_t r = idx >> 3;
                uint32_t c2 = (idx & 7u) * 2u;
                *reinterpret_cast<uint32_t*>(&smem.ab.s_t16[32u + r][16u + c2]) =
                    *reinterpret_cast<const uint32_t*>(&s_W16[32u + r][80u + c2]);
            }
        } else if (wid == 2u) {
            tc_mm16(&s_W16[16][80], 136u, &s_W16[32][112], 136u, &s_W16[16][96], 136u, nullptr, 0u, false);
        }
        __syncthreads();
        // 3b.3: T20 = -(Q20 + T21 @ P10) -> s_t16[32..47][0..15]
        if (wid == 0u) {
            tc_mm16(&smem.ab.s_t16[32][0], 50u, &s_W16[32][80], 136u, &s_W16[0][96], 136u, &s_W16[16][80], 136u, true);
        }
        __syncthreads();

        // 4. `U[48, V_TILE] = T[48, 48] @ (beta * V)[48, V_TILE]` kept directly in registers `u_reg`!
        float u_reg[MAX_U_TILES][4];
        #pragma unroll
        for (uint32_t slot = 0u; slot < MAX_U_TILES; ++slot) {
            uint32_t tile = wid + slot * static_cast<uint32_t>(N_WARPS);
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            if (tile < U_TILES_TOTAL) {
                uint32_t mt = tile / N_TILES;
                uint32_t nt = tile - mt * N_TILES;
                uint32_t m_lo = mt * 16u + g;
                uint32_t m_hi = m_lo + 8u;
                uint32_t d0_col = nt * 8u;
                uint32_t k_lim = min(48u, (mt + 1u) * 16u);
                for (uint32_t du = 0u; du < k_lim; du += 16u) {
                    uint32_t ul = du + k_lo;
                    uint32_t uh = du + k_hi;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.ab.s_t16[m_lo][ul]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.ab.s_t16[m_hi][ul]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.ab.s_t16[m_lo][uh]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.ab.s_t16[m_hi][uh]);
                    uint32_t b0, b1;
                    nc_ldmatrix_x2_trans(b0, b1, &s_W16[du + ld_mat * 8u + ld_row][d0_col]);
                    st_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
                }
            }
            u_reg[slot][0] = d0; u_reg[slot][1] = d1; u_reg[slot][2] = d2; u_reg[slot][3] = d3;
        }
        __syncthreads();

        // 5a. Scale `s_t16` columns in-place using precomputed `s_bscale_h2[24]` (single __hmul2!).
        for (uint32_t m = wid; m < M; m += static_cast<uint32_t>(N_WARPS)) {
            if (lane < 24u) {
                uint32_t u0 = lane * 2u;
                if (u0 <= m) {
                    __half2 hv = *reinterpret_cast<const __half2*>(&smem.ab.s_t16[m][u0]);
                    *reinterpret_cast<__half2*>(&smem.ab.s_t16[m][u0]) = __hmul2(hv, s_bscale_h2[lane]);
                }
            }
        }
        __syncthreads();

        // 5b. `W[48, 128] = (T * diag(beta * exp_gc)) @ K_norm` -> `s_W16`.
        for (uint32_t tile = wid; tile < 48u; tile += static_cast<uint32_t>(N_WARPS)) {
            uint32_t mt = tile >> 4;
            uint32_t nt = tile & 15u;
            uint32_t m_lo = mt * 16u + g;
            uint32_t m_hi = m_lo + 8u;
            uint32_t d0_col = nt * 8u;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            uint32_t k_lim = min(48u, (mt + 1u) * 16u);
            for (uint32_t du = 0u; du < k_lim; du += 16u) {
                uint32_t ul = du + k_lo;
                uint32_t uh = du + k_hi;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.ab.s_t16[m_lo][ul]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.ab.s_t16[m_hi][ul]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.ab.s_t16[m_lo][uh]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.ab.s_t16[m_hi][uh]);
                uint32_t b0, b1;
                nc_ldmatrix_x2_trans(b0, b1, &s_K16[du + ld_mat * 8u + ld_row][d0_col]);
                st_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
            }
            uint32_t dc0 = d0_col + t_grp * 2u;
            if (m_lo < n_m) {
                *reinterpret_cast<uint32_t*>(&s_W16[m_lo][dc0]) =
                    pack_f16x2_rn(fminf(fmaxf(d0, -65504.0f), 65504.0f), fminf(fmaxf(d1, -65504.0f), 65504.0f));
            } else {
                *reinterpret_cast<uint32_t*>(&s_W16[m_lo][dc0]) = 0u;
            }
            if (m_hi < n_m) {
                *reinterpret_cast<uint32_t*>(&s_W16[m_hi][dc0]) =
                    pack_f16x2_rn(fminf(fmaxf(d2, -65504.0f), 65504.0f), fminf(fmaxf(d3, -65504.0f), 65504.0f));
            } else {
                *reinterpret_cast<uint32_t*>(&s_W16[m_hi][dc0]) = 0u;
            }
        }
        __syncthreads();

        // 5c. Now `smem.ab` is dead! Pack FP16 `s_Sf16` from `s_reg` (`s_K16` scaling moves into Phase 6!).
        #pragma unroll
        for (uint32_t t = 0u; t < S_TILES_PER_WARP; ++t) {
            uint32_t tidx = wid * S_TILES_PER_WARP + t;
            uint32_t k0 = (tidx & 7u) * 16u;
            uint32_t vn0 = (tidx >> 3) * 8u;
            uint32_t vc0 = vn0 + t_grp * 2u;
            uint32_t vc1 = vc0 + 1u;
            smem.rec.s_Sf16[vc0][k0 + g]      = __half_as_ushort(__float2half_rn(fminf(fmaxf(s_reg[t][0], -65504.0f), 65504.0f)));
            smem.rec.s_Sf16[vc1][k0 + g]      = __half_as_ushort(__float2half_rn(fminf(fmaxf(s_reg[t][1], -65504.0f), 65504.0f)));
            smem.rec.s_Sf16[vc0][k0 + g + 8u] = __half_as_ushort(__float2half_rn(fminf(fmaxf(s_reg[t][2], -65504.0f), 65504.0f)));
            smem.rec.s_Sf16[vc1][k0 + g + 8u] = __half_as_ushort(__float2half_rn(fminf(fmaxf(s_reg[t][3], -65504.0f), 65504.0f)));
        }
        __syncthreads();

        // 6. `D[48, V_TILE] = U - W[48, 128] @ S^T[128, V_TILE]` -> `smem.rec.s_Dt[V_TILE][56]`,
        //    overlapped with scaling `s_K16` in-place to `K_dec` (disjoint buffers!).
        #pragma unroll
        for (uint32_t slot = 0u; slot < MAX_U_TILES; ++slot) {
            uint32_t tile = wid + slot * static_cast<uint32_t>(N_WARPS);
            if (tile < U_TILES_TOTAL) {
                uint32_t mt = tile / N_TILES;
                uint32_t nt = tile - mt * N_TILES;
                uint32_t m_lo = mt * 16u + g;
                uint32_t m_hi = m_lo + 8u;
                uint32_t vn0 = nt * 8u;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                #pragma unroll
                for (uint32_t dk = 0u; dk < 128u; dk += 16u) {
                    uint32_t kl = dk + k_lo;
                    uint32_t kh = dk + k_hi;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_W16[m_lo][kl]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_W16[m_hi][kl]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_W16[m_lo][kh]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_W16[m_hi][kh]);
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.rec.s_Sf16[vn0 + g][kl]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.rec.s_Sf16[vn0 + g][kh]);
                    st_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
                }
                uint32_t vc0 = vn0 + t_grp * 2u;
                uint32_t vc1 = vc0 + 1u;
                if (m_lo < n_m) {
                    smem.rec.s_Dt[vc0][m_lo] = __half_as_ushort(__float2half_rn(fminf(fmaxf(u_reg[slot][0] - d0, -65504.0f), 65504.0f)));
                    smem.rec.s_Dt[vc1][m_lo] = __half_as_ushort(__float2half_rn(fminf(fmaxf(u_reg[slot][1] - d1, -65504.0f), 65504.0f)));
                } else {
                    smem.rec.s_Dt[vc0][m_lo] = 0u;
                    smem.rec.s_Dt[vc1][m_lo] = 0u;
                }
                if (m_hi < n_m) {
                    smem.rec.s_Dt[vc0][m_hi] = __half_as_ushort(__float2half_rn(fminf(fmaxf(u_reg[slot][2] - d2, -65504.0f), 65504.0f)));
                    smem.rec.s_Dt[vc1][m_hi] = __half_as_ushort(__float2half_rn(fminf(fmaxf(u_reg[slot][3] - d3, -65504.0f), 65504.0f)));
                } else {
                    smem.rec.s_Dt[vc0][m_hi] = 0u;
                    smem.rec.s_Dt[vc1][m_hi] = 0u;
                }
            }
        }
        // Vectorized uint4 in-place scaling of `s_K16` -> `K_dec` (disjoint from Phase 6!).
        for (uint32_t m = wid; m < M; m += static_cast<uint32_t>(N_WARPS)) {
            if (lane < 16u && m < n_m) {
                __half2 hdec = __float2half2_rn(s_kdec[m / 3u]);
                uint4 v = reinterpret_cast<const uint4*>(s_K16[m])[lane];
                __half2* p = reinterpret_cast<__half2*>(&v);
                p[0] = __hmul2(p[0], hdec);
                p[1] = __hmul2(p[1], hdec);
                p[2] = __hmul2(p[2], hdec);
                p[3] = __hmul2(p[3], hdec);
                reinterpret_cast<uint4*>(s_K16[m])[lane] = v;
            }
        }
        __syncthreads();

        // 7a. Warps 0..N_TILES-1 compute `O = exp(gc)*Q@S^T + QK@D` and store directly to global `out`.
        if (wid < N_TILES) {
            uint32_t nt = wid;
            uint32_t vn0 = nt * 8u;
            float oi0 = 0.0f, oi1 = 0.0f, oi2 = 0.0f, oi3 = 0.0f;
            #pragma unroll
            for (uint32_t dk = 0u; dk < 128u; dk += 16u) {
                uint32_t kl = dk + k_lo;
                uint32_t kh = dk + k_hi;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q16[g][kl]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Q16[g + 8u][kl]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q16[g][kh]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Q16[g + 8u][kh]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.rec.s_Sf16[vn0 + g][kl]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.rec.s_Sf16[vn0 + g][kh]);
                st_mma_m16n8k16_f16(oi0, oi1, oi2, oi3, a0, a1, a2, a3, b0, b1, oi0, oi1, oi2, oi3);
            }
            float oa0 = 0.0f, oa1 = 0.0f, oa2 = 0.0f, oa3 = 0.0f;
            #pragma unroll
            for (uint32_t dm = 0u; dm < 48u; dm += 16u) {
                uint32_t ml = dm + k_lo;
                uint32_t mh = dm + k_hi;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_QK[g][ml]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_QK[g + 8u][ml]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_QK[g][mh]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_QK[g + 8u][mh]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.rec.s_Dt[vn0 + g][ml]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.rec.s_Dt[vn0 + g][mh]);
                st_mma_m16n8k16_f16(oa0, oa1, oa2, oa3, a0, a1, a2, a3, b0, b1, oa0, oa1, oa2, oa3);
            }
            uint32_t vc0 = t_grp * 2u;
            if (g < n_tok) {
                float eg = s_exp_gc[g];
                float* dst = out + (static_cast<size_t>(t0 + g) * H + h) * 64u + v0 + vn0;
                *reinterpret_cast<float2*>(&dst[vc0]) = make_float2(fmaf(oi0, eg, oa0), fmaf(oi1, eg, oa1));
            }
            if (g + 8u < n_tok) {
                float eg = s_exp_gc[g + 8u];
                float* dst = out + (static_cast<size_t>(t0 + g + 8u) * H + h) * 64u + v0 + vn0;
                *reinterpret_cast<float2*>(&dst[vc0]) = make_float2(fmaf(oi2, eg, oa2), fmaf(oi3, eg, oa3));
            }
        }

        // 7b. ALL warps update register-resident state `S = exp(gc_last) * S + K_dec^T @ D`.
        {
            const float decay_last = s_exp_gc[n_tok - 1u];
            const uint32_t mat = lane >> 3;
            const uint32_t row_in = lane & 7u;
            #pragma unroll
            for (uint32_t t = 0u; t < S_TILES_PER_WARP; ++t) {
                uint32_t tidx = wid * S_TILES_PER_WARP + t;
                uint32_t k0 = (tidx & 7u) * 16u;
                uint32_t vn0 = (tidx >> 3) * 8u;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                #pragma unroll
                for (uint32_t dm = 0u; dm < 48u; dm += 16u) {
                    uint32_t a0, a1, a2, a3;
                    uint32_t sm_m = dm + ((mat >> 1) * 8u) + row_in;
                    uint32_t sm_k = k0 + ((mat & 1u) * 8u);
                    nc_ldmatrix_x4_trans(a0, a1, a2, a3, &s_K16[sm_m][sm_k]);
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.rec.s_Dt[vn0 + g][dm + k_lo]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.rec.s_Dt[vn0 + g][dm + k_hi]);
                    st_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
                }
                s_reg[t][0] = fmaf(s_reg[t][0], decay_last, d0);
                s_reg[t][1] = fmaf(s_reg[t][1], decay_last, d1);
                s_reg[t][2] = fmaf(s_reg[t][2], decay_last, d2);
                s_reg[t][3] = fmaf(s_reg[t][3], decay_last, d3);
            }
        }
        __syncthreads();
    }

    // Store final FP32 state S from registers back to `state_out` ONCE.
    #pragma unroll
    for (uint32_t t = 0u; t < S_TILES_PER_WARP; ++t) {
        uint32_t tidx = wid * S_TILES_PER_WARP + t;
        uint32_t k0 = (tidx & 7u) * 16u;
        uint32_t vn0 = (tidx >> 3) * 8u;
        uint32_t vc0 = v0 + vn0 + t_grp * 2u;
        uint32_t vc1 = vc0 + 1u;
        size_t row0 = (static_cast<size_t>(h) * 64u + vc0) * 128u;
        size_t row1 = (static_cast<size_t>(h) * 64u + vc1) * 128u;
        state_out[row0 + k0 + g]      = s_reg[t][0];
        state_out[row1 + k0 + g]      = s_reg[t][1];
        state_out[row0 + k0 + g + 8u] = s_reg[t][2];
        state_out[row1 + k0 + g + 8u] = s_reg[t][3];
    }
    // Store final 3 raw FP32 conv_state rows when non-aliasing `conv_state_out` is provided.
    // (When caller updates `conv_state` in-place, it passes `conv_state_out == nullptr` and runs
    //  `smalltide_qwen4_gdn_conv1d_state_from_bf16` afterward to avoid cross-CTA Q/K races.)
    if constexpr (FUSE_CONV) {
        if (conv_state_out != nullptr) {
            if (v0 == 0u && owns_qk_conv) {
                conv_state_out[0u * QKV_STRIDE + c_slot0] = cs0_0;
                conv_state_out[1u * QKV_STRIDE + c_slot0] = cs1_0;
                conv_state_out[2u * QKV_STRIDE + c_slot0] = cs2_0;
                if constexpr (N_WARPS < 16) {
                    conv_state_out[0u * QKV_STRIDE + c_slot1] = cs0_1;
                    conv_state_out[1u * QKV_STRIDE + c_slot1] = cs1_1;
                    conv_state_out[2u * QKV_STRIDE + c_slot1] = cs2_1;
                }
                if constexpr (N_WARPS == 4) {
                    conv_state_out[0u * QKV_STRIDE + c_slot1b] = cs0_1b;
                    conv_state_out[1u * QKV_STRIDE + c_slot1b] = cs1_1b;
                    conv_state_out[2u * QKV_STRIDE + c_slot1b] = cs2_1b;
                    conv_state_out[0u * QKV_STRIDE + c_slot1c] = cs0_1c;
                    conv_state_out[1u * QKV_STRIDE + c_slot1c] = cs1_1c;
                    conv_state_out[2u * QKV_STRIDE + c_slot1c] = cs2_1c;
                }
            }
            if (owns_v_conv) {
                conv_state_out[0u * QKV_STRIDE + c_slot2] = cs0_v;
                conv_state_out[1u * QKV_STRIDE + c_slot2] = cs1_v;
                conv_state_out[2u * QKV_STRIDE + c_slot2] = cs2_v;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 2) void smalltide_nemochonk_gdp_fused_bf16_v8(
    float* __restrict__ out,
    float* __restrict__ state_out,
    const float* __restrict__ state_in,
    const uint16_t* __restrict__ qkv_conv_bf16,
    const float* __restrict__ a_raw,
    const float* __restrict__ b_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float decay_lower_bound,
    uint32_t rows
) {
    nc_gdp_fused_bf16_impl<8, 4>(
        out, state_out, state_in, qkv_conv_bf16, a_raw, b_raw, a_log, dt_bias, decay_lower_bound, rows
    );
}

extern "C" __global__ __launch_bounds__(128, 2) void smalltide_nemochonk_gdp_fused_bf16_v16(
    float* __restrict__ out,
    float* __restrict__ state_out,
    const float* __restrict__ state_in,
    const uint16_t* __restrict__ qkv_conv_bf16,
    const float* __restrict__ a_raw,
    const float* __restrict__ b_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float decay_lower_bound,
    uint32_t rows
) {
    nc_gdp_fused_bf16_impl<16, 4>(
        out, state_out, state_in, qkv_conv_bf16, a_raw, b_raw, a_log, dt_bias, decay_lower_bound, rows
    );
}

extern "C" __global__ __launch_bounds__(256, 1) void smalltide_nemochonk_gdp_fused_bf16_v32(
    float* __restrict__ out,
    float* __restrict__ state_out,
    const float* __restrict__ state_in,
    const uint16_t* __restrict__ qkv_conv_bf16,
    const float* __restrict__ a_raw,
    const float* __restrict__ b_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float decay_lower_bound,
    uint32_t rows
) {
    nc_gdp_fused_bf16_impl<32, 8>(
        out, state_out, state_in, qkv_conv_bf16, a_raw, b_raw, a_log, dt_bias, decay_lower_bound, rows
    );
}

// Wave 10L-1: Fused causal depthwise conv1d (k=4) + SiLU + chunkwise WY + recurrent GDP (V_TILE=32, N_WARPS=8).
// Eliminates the 70.86 GB qkv_conv_bf16 DRAM round-trip and 128 conv1d launches on GB10 with +0 B SMEM/VRAM.
// When `conv_state_out != nullptr` (must not alias `conv_state_in`), writes final 3 raw FP32 history rows
// for all `rows >= 1` (including `rows < 3` shift semantics). When aliasing, caller passes `nullptr` and
// runs `smalltide_qwen4_gdn_conv1d_state_from_bf16` afterward (`rows >= 3`).
extern "C" __global__ __launch_bounds__(256, 1) void smalltide_nemochonk_gdp_conv_fused_bf16_v32(
    float* __restrict__ out,
    float* __restrict__ state_out,
    const float* __restrict__ state_in,
    float* __restrict__ conv_state_out,
    const float* __restrict__ conv_state_in,
    const uint16_t* __restrict__ qkv_bf16,
    const float* __restrict__ conv_weight,
    const float* __restrict__ a_raw,
    const float* __restrict__ b_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float decay_lower_bound,
    uint32_t rows
) {
    nc_gdp_fused_bf16_impl<32, 8, true>(
        out, state_out, state_in, qkv_bf16, a_raw, b_raw, a_log, dt_bias, decay_lower_bound, rows,
        conv_state_out, conv_state_in, conv_weight
    );
}

// Wave 20F-2: N_WARPS=16 (blk=512, 48 CTAs = 100% GB10 SMs, ZERO redundant Q/K/A/T/W compute,
// 2x occupancy, 1 Q/K conv channel per thread!). Beats v32 by 1.19x on sm_121 (STACK:0, LOCAL:0).
extern "C" __global__ __launch_bounds__(512, 1) void smalltide_nemochonk_gdp_conv_fused_bf16_v32_w16(
    float* __restrict__ out,
    float* __restrict__ state_out,
    const float* __restrict__ state_in,
    float* __restrict__ conv_state_out,
    const float* __restrict__ conv_state_in,
    const uint16_t* __restrict__ qkv_bf16,
    const float* __restrict__ conv_weight,
    const float* __restrict__ a_raw,
    const float* __restrict__ b_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float decay_lower_bound,
    uint32_t rows
) {
    nc_gdp_fused_bf16_impl<32, 16, true, true>(
        out, state_out, state_in, qkv_bf16, a_raw, b_raw, a_log, dt_bias, decay_lower_bound, rows,
        conv_state_out, conv_state_in, conv_weight
    );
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
    float4 s0 = st_ld_cs_f4(s4 + (head_v0 + 0u) * 32u + lane);
    float4 s1 = st_ld_cs_f4(s4 + (head_v0 + 1u) * 32u + lane);
    float4 s2 = st_ld_cs_f4(s4 + (head_v0 + 2u) * 32u + lane);
    float4 s3 = st_ld_cs_f4(s4 + (head_v0 + 3u) * 32u + lane);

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

    st_st_cs_f4(s4 + (head_v0 + 0u) * 32u + lane, s0);
    st_st_cs_f4(s4 + (head_v0 + 1u) * 32u + lane, s1);
    st_st_cs_f4(s4 + (head_v0 + 2u) * 32u + lane, s2);
    st_st_cs_f4(s4 + (head_v0 + 3u) * 32u + lane, s3);
}

struct GdpRollbackMultiArgs {
    uint64_t a_log[32];
    uint64_t dt_bias[32];
    uint64_t state[8][32];
    uint64_t qkv[8][32];
    uint64_t a_raw[8][32];
    uint64_t b_raw[8][32];
    uint32_t rows[8];
    uint32_t n_layers;
    uint32_t n_lanes;
};

// Grid: (num_heads, 4 * n_lanes, n_layers), Block: 128.
// Fuses all rejected lanes (up to 8) and up to 32 GDP layers into ONE launch.
// `a_log[li]` & `dt_bias[li]` are shared across all lanes in the same `blockIdx.z` wave.
extern "C" __global__ void smalltide_nemochonk_gdp_recurrent_rollback_batch_multi_f32(
    const __grid_constant__ GdpRollbackMultiArgs a,
    uint32_t num_heads,
    uint32_t num_householder,
    float decay_lower_bound
) {
    uint32_t h = blockIdx.x;
    uint32_t lane_i = blockIdx.y >> 2;
    uint32_t v_tile = blockIdx.y & 3u;
    uint32_t li = blockIdx.z;
    if (lane_i >= a.n_lanes || li >= a.n_layers || h >= num_heads) return;
    uint32_t rows = a.rows[lane_i];
    if (rows == 0u) return;

    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t v0 = v_tile * 16u + wid * 4u;
    if (v0 + 3u >= 64u) return;

    float4* s4 = reinterpret_cast<float4*>(a.state[lane_i][li]);
    const float* qkv_conv = reinterpret_cast<const float*>(a.qkv[lane_i][li]);
    const float* a_raw = reinterpret_cast<const float*>(a.a_raw[lane_i][li]);
    const float* b_raw = reinterpret_cast<const float*>(a.b_raw[lane_i][li]);
    const float* a_log = reinterpret_cast<const float*>(a.a_log[li]);
    const float* dt_bias = reinterpret_cast<const float*>(a.dt_bias[li]);

    size_t head_v0 = static_cast<size_t>(h) * 64u + v0;
    float4 s0 = st_ld_cs_f4(s4 + (head_v0 + 0u) * 32u + lane);
    float4 s1 = st_ld_cs_f4(s4 + (head_v0 + 1u) * 32u + lane);
    float4 s2 = st_ld_cs_f4(s4 + (head_v0 + 2u) * 32u + lane);
    float4 s3 = st_ld_cs_f4(s4 + (head_v0 + 3u) * 32u + lane);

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

    st_st_cs_f4(s4 + (head_v0 + 0u) * 32u + lane, s0);
    st_st_cs_f4(s4 + (head_v0 + 1u) * 32u + lane, s1);
    st_st_cs_f4(s4 + (head_v0 + 2u) * 32u + lane, s2);
    st_st_cs_f4(s4 + (head_v0 + 3u) * 32u + lane, s3);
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

// Grid: (rows, 1, 1), Block: 256.
// Fused `gdp_rmsnorm_gated` + per-row FP8 E4M3FN quant (bit-exact with `smalltide_f32_to_fp8_rows`).
// Caller MUST ensure `out_fp8` does not alias `o_in` or `z_gate`.
extern "C" __global__ void smalltide_nemochonk_gdp_rmsnorm_gated_fp8(
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_fp8_scale,
    const float* __restrict__ o_in,
    const float* __restrict__ z_gate,
    const float* __restrict__ weight,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t rows,
    float eps
) {
    uint32_t r = blockIdx.x;
    if (r >= rows) return;
    uint32_t tid = threadIdx.x;
    uint32_t total = num_heads * head_dim;
    const float* op = o_in + static_cast<size_t>(r) * total;
    const float* zp = z_gate + static_cast<size_t>(r) * total;
    uint8_t* dst_fp8 = out_fp8 + static_cast<size_t>(r) * total;

    __shared__ float s_w[8];
    __shared__ float s_max[8];

    bool aligned4 = ((head_dim & 3u) == 0u)
        && ((reinterpret_cast<uintptr_t>(o_in) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(z_gate) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(weight) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(out_fp8) & 3u) == 0u);

    // Zero-barrier sub-warp fast path for `head_dim == 64`, `total <= 2048` (covers NemoChonk 24x64=1536).
    if (aligned4 && head_dim == 64u && total <= 2048u) {
        uint32_t total_d4 = total >> 2; // `num_heads * 16`
        const float4* o4 = reinterpret_cast<const float4*>(op);
        const float4* z4 = reinterpret_cast<const float4*>(zp);
        const float4* w4 = reinterpret_cast<const float4*>(weight);
        uint32_t* po_fp8 = reinterpret_cast<uint32_t*>(dst_fp8);
        st_pdl_wait();

        float4 yreg[2];
        float amax = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 2u; ++k) {
            uint32_t i = tid + k * 256u;
            bool valid = i < total_d4;
            float sq = 0.0f;
            float4 m = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 wv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (valid) {
                float4 ov = o4[i];
                float4 zv = z4[i];
                wv = __ldg(w4 + i);
                m.x = ov.x * nc_silu(zv.x);
                m.y = ov.y * nc_silu(zv.y);
                m.z = ov.z * nc_silu(zv.z);
                m.w = ov.w * nc_silu(zv.w);
                sq = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, fmaf(m.w, m.w, 0.0f))));
            }
            // 16 consecutive threads hold 1 complete 64-elem head (`__shfl_xor_sync` uniform across warp).
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 8);
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
            if (valid) {
                float inv = rsqrtf(sq * (1.0f / 64.0f) + eps);
                float4 y = make_float4(
                    m.x * inv * wv.x,
                    m.y * inv * wv.y,
                    m.z * inv * wv.z,
                    m.w * inv * wv.w
                );
                yreg[k] = y;
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w))));
            }
        }
        float row_max = nc_block256_max(amax, s_max);
        float scale = (row_max > 1e-12f) ? (row_max / 448.0f) : 1.0f;
        float inv_q = (row_max > 1e-12f) ? (448.0f / row_max) : 0.0f;
        if (tid == 0u) out_fp8_scale[r] = scale;
        #pragma unroll
        for (uint32_t k = 0u; k < 2u; ++k) {
            uint32_t i = tid + k * 256u;
            if (i < total_d4) {
                po_fp8[i] = nc_pack_fp8x4_e4m3fn(yreg[k], inv_q);
            }
        }
        return;
    }

    st_pdl_wait();
    float amax = 0.0f;
    for (uint32_t h = 0u; h < num_heads; ++h) {
        size_t ho = static_cast<size_t>(h) * head_dim;
        float sq = 0.0f;
        for (uint32_t j = tid; j < head_dim; j += blockDim.x) {
            float mj = op[ho + j] * nc_silu(zp[ho + j]);
            sq = fmaf(mj, mj, sq);
        }
        float inv = rsqrtf(nc_block256_sum(sq, s_w) / static_cast<float>(head_dim) + eps);
        for (uint32_t j = tid; j < head_dim; j += blockDim.x) {
            float y = (op[ho + j] * nc_silu(zp[ho + j])) * inv * weight[ho + j];
            amax = fmaxf(amax, fabsf(y));
        }
    }
    float row_max = nc_block256_max(amax, s_max);
    float scale = (row_max > 1e-12f) ? (row_max / 448.0f) : 1.0f;
    float inv_q = (row_max > 1e-12f) ? (448.0f / row_max) : 0.0f;
    if (tid == 0u) out_fp8_scale[r] = scale;
    for (uint32_t h = 0u; h < num_heads; ++h) {
        size_t ho = static_cast<size_t>(h) * head_dim;
        float sq = 0.0f;
        for (uint32_t j = tid; j < head_dim; j += blockDim.x) {
            float mj = op[ho + j] * nc_silu(zp[ho + j]);
            sq = fmaf(mj, mj, sq);
        }
        float inv = rsqrtf(nc_block256_sum(sq, s_w) / static_cast<float>(head_dim) + eps);
        for (uint32_t j = tid; j < head_dim; j += blockDim.x) {
            float y = (op[ho + j] * nc_silu(zp[ho + j])) * inv * weight[ho + j];
            dst_fp8[ho + j] = nc_pack_fp8x1_e4m3fn(y, inv_q);
        }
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

// Block-per-row LayerNorm + per-row FP8 E4M3FN quant (bit-exact with `smalltide_f32_to_fp8_rows`).
// Grid = (rows, 1, 1), Block = 256. Caller MUST ensure `out_fp8` does not alias `x`.
extern "C" __global__ void smalltide_nemochonk_layernorm_fp8(
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_fp8_scale,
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
    uint8_t* dst_fp8 = out_fp8 + static_cast<size_t>(r) * dim;

    __shared__ float s_w[8];
    __shared__ float s_max[8];
    bool aligned4 = ((dim & 3u) == 0u)
        && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(out_fp8) & 3u) == 0u)
        && ((reinterpret_cast<uintptr_t>(weight) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(bias) & 15u) == 0u);

    if (aligned4 && dim <= 3072u) {
        uint32_t d4 = dim >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xp);
        const float4* w4 = reinterpret_cast<const float4*>(weight);
        const float4* b4 = reinterpret_cast<const float4*>(bias);
        uint32_t* po_fp8 = reinterpret_cast<uint32_t*>(dst_fp8);
        st_pdl_wait();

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
        float amax = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 3u; ++k) {
            uint32_t i = tid + k * 256u;
            if (i < d4) {
                float4 wv = __ldg(w4 + i);
                float4 bv = __ldg(b4 + i);
                float4 v = vreg[k];
                float4 y = make_float4(
                    fmaf(v.x * inv, wv.x, bv.x),
                    fmaf(v.y * inv, wv.y, bv.y),
                    fmaf(v.z * inv, wv.z, bv.z),
                    fmaf(v.w * inv, wv.w, bv.w)
                );
                vreg[k] = y;
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w))));
            }
        }
        float row_max = nc_block256_max(amax, s_max);
        float scale = (row_max > 1e-12f) ? (row_max / 448.0f) : 1.0f;
        float inv_q = (row_max > 1e-12f) ? (448.0f / row_max) : 0.0f;
        if (tid == 0u) out_fp8_scale[r] = scale;
        #pragma unroll
        for (uint32_t k = 0u; k < 3u; ++k) {
            uint32_t i = tid + k * 256u;
            if (i < d4) {
                po_fp8[i] = nc_pack_fp8x4_e4m3fn(vreg[k], inv_q);
            }
        }
        return;
    }

    st_pdl_wait();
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
    float amax = 0.0f;
    for (uint32_t d = tid; d < dim; d += blockDim.x) {
        float y = fmaf((xp[d] - mean) * inv, weight[d], bias[d]);
        amax = fmaxf(amax, fabsf(y));
    }
    float row_max = nc_block256_max(amax, s_max);
    float scale = (row_max > 1e-12f) ? (row_max / 448.0f) : 1.0f;
    float inv_q = (row_max > 1e-12f) ? (448.0f / row_max) : 0.0f;
    if (tid == 0u) out_fp8_scale[r] = scale;
    for (uint32_t d = tid; d < dim; d += blockDim.x) {
        float y = fmaf((xp[d] - mean) * inv, weight[d], bias[d]);
        dst_fp8[d] = nc_pack_fp8x1_e4m3fn(y, inv_q);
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

__device__ __forceinline__ uint16_t nc_f32_to_ordered_bf16_u16(float f) {
    uint16_t b = f32_to_bf16_rne(f);
    if (b == 0x8000u) b = 0x0000u; // -0.0 -> +0.0
    if ((b & 0x7F80u) == 0x7F80u && (b & 0x007Fu) != 0u) return 0u; // NaN -> below all finite
    return (b & 0x8000u) ? static_cast<uint16_t>(~b) : static_cast<uint16_t>(b ^ 0x8000u);
}

// Wave 17A: Strict BF16/FP16 64-query-row x 128-key CTA DSA indexer score kernel.
// Reads pure FP16 `ik_cache` ONCE per 64 query rows (8x fewer DRAM reads than the 8-row kernel!),
// processes 2 x 32-row halves reusing resident `s_ik[128][128]` (32 KiB XOR-swizzled via cp.async),
// uses native `m16n8k16` FP16->FP32 Tensor Core MMA with per-row Q scaling (zero FP16 overflow/underflow),
// and writes coalesced 16-bit order-preserving BF16 scores (`st.global.cs.u32`) for `topk_1024_u16`.
// Total static SMEM = 32,768 + 8,192 + 128 + 128 = 41,216 B (40.25 KiB < 48 KiB, zero opt-in!).
// Grid: (ceil((pos0 + rows) / 128), ceil(rows / 64), 1), Block: 256 (8 warps = 2x4 warp tiles).
extern "C" __global__ __launch_bounds__(256, 2) void smalltide_nemochonk_dsa_indexer_score_mma_fp16_bf16sc(
    uint16_t* __restrict__ scores_scratch,
    const float* __restrict__ q_idx,
    const float* __restrict__ w_idx_raw,
    const uint16_t* __restrict__ ik_cache,
    const uint32_t* __restrict__ page_table,
    uint32_t pos0,
    uint32_t rows,
    uint32_t score_stride,
    uint32_t topk
) {
    const uint32_t r0 = blockIdx.y * 64u;
    const uint32_t end = pos0 + min(rows, r0 + 64u);
    const uint32_t key_base = blockIdx.x * 128u;
    if (r0 >= rows || end <= topk || key_base >= end) return;

    __shared__ __align__(16) uint16_t s_ik[128u * 128u];
    __shared__ __align__(16) uint16_t s_q[32u * 128u];
    __shared__ float s_q_sc[32u];
    __shared__ float s_q_w[32u];

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2u;
    const uint32_t t = lane & 3u;
    const uint32_t wr = wid >> 2u; // 0..1 -> 16 query rows/warp (1 x M16)
    const uint32_t wn = wid & 3u;  // 0..3 -> 32 keys/warp (4 x N8)
    const float inv_sqrt_512 = 0.04419417382415922f;

    // A 128-key tile starts on a multiple of 128, so it spans at most two 64-token pages.
    const uint32_t pg_idx = key_base >> 6u;
    const uint32_t page0 = (page_table != nullptr) ? __ldg(page_table + pg_idx) : pg_idx;
    const uint32_t page1 = (key_base + 64u < end)
        ? ((page_table != nullptr) ? __ldg(page_table + pg_idx + 1u) : (pg_idx + 1u))
        : page0;

    // Async-load pure FP16 `ik_cache[128, 128]` into XOR-swizzled SMEM ONCE (8 x 16B/thread).
    uint4* s_ik_u4 = reinterpret_cast<uint4*>(s_ik);
    const uint4* ik_u4 = reinterpret_cast<const uint4*>(ik_cache);
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        uint32_t idx16 = tid + i * 256u;
        uint32_t k_local = idx16 >> 4u; // 0..127
        uint32_t c16 = idx16 & 15u;     // 0..15 (8 FP16 = 16B)
        uint4* dst_u4 = s_ik_u4 + k_local * 16u + (c16 ^ (k_local & 7u));
        if (key_base + k_local < end) {
            uint32_t phys = (((k_local < 64u) ? page0 : page1) << 6u) | (k_local & 63u);
            st_cp_async16(dst_u4, ik_u4 + static_cast<size_t>(phys) * 16u + c16);
        } else {
            *dst_u4 = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    st_cp_async_commit();

    const uint32_t b_row_base0 = wn * 32u + (lane & 7u) + ((lane >> 4u) << 3u);
    const uint32_t b_row_base1 = b_row_base0 + 16u;
    const uint32_t b_k_off = (lane >> 3u) & 1u;
    const uint32_t a_row_base = wr * 16u + (lane & 15u);
    const uint32_t a_k_off = lane >> 4u;
    const uint32_t row_lo = wr * 16u + g;
    const uint32_t row_hi = row_lo + 8u;
    const bool aligned_u32 = ((score_stride & 1u) == 0u);

    uint2* s_q_u2 = reinterpret_cast<uint2*>(s_q);
    bool ik_ready = false;

    #pragma unroll 1
    for (uint32_t rh = 0u; rh < 2u; ++rh) {
        const uint32_t r_half = r0 + rh * 32u;
        const uint32_t half_end = pos0 + min(rows, r_half + 32u);
        if (r_half >= rows || half_end <= topk || key_base >= half_end) continue;

        float acc[4][4];
        #pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            acc[nj][0] = 0.0f;
            acc[nj][1] = 0.0f;
            acc[nj][2] = 0.0f;
            acc[nj][3] = 0.0f;
        }

        #pragma unroll 1
        for (uint32_t h = 0u; h < 4u; ++h) {
            if (h > 0u || (rh > 0u && ik_ready)) __syncthreads();

            // Load & per-row-scale `q_idx[r_half..+31, h, 0..127]` -> FP16 in XOR-swizzled SMEM.
            // Overlaps `h=0, rh=0` with `s_ik` cp.async DRAM transfer!
            #pragma unroll 1
            for (uint32_t rr = wid; rr < 32u; rr += 8u) {
                const uint32_t q_row = r_half + rr;
                float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (q_row < rows) {
                    const float4* q4 = reinterpret_cast<const float4*>(
                        q_idx + (static_cast<size_t>(q_row) * 4u + h) * 128u
                    );
                    qv = __ldg(q4 + lane);
                }
                float qmax = wave32_max(fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w))));
                // Scale max(|q|) to 64.0 to avoid both FP16 overflow and subnormal underflow.
                float qsc = (qmax > 0.0f) ? (qmax * (1.0f / 64.0f)) : 1.0f;
                float qinv = (qmax > 0.0f) ? (64.0f / qmax) : 0.0f;
                uint32_t c16 = lane >> 1u; // 0..15 (4 elems/lane -> 2 lanes per 16B chunk)
                uint32_t sub = lane & 1u;
                s_q_u2[rr * 32u + ((c16 ^ (rr & 7u)) << 1u) + sub] = make_uint2(
                    pack_f16x2_rn(qv.x * qinv, qv.y * qinv),
                    pack_f16x2_rn(qv.z * qinv, qv.w * qinv)
                );
                if (lane == 0u) {
                    s_q_sc[rr] = (q_row < rows) ? qsc : 0.0f;
                    s_q_w[rr] = (q_row < rows)
                        ? (__ldg(w_idx_raw + static_cast<size_t>(q_row) * 4u + h) * inv_sqrt_512)
                        : 0.0f;
                }
            }
            if (!ik_ready) {
                st_cp_async_wait(0u);
                ik_ready = true;
            }
            __syncthreads();

            float dots[4][4];
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                dots[nj][0] = 0.0f;
                dots[nj][1] = 0.0f;
                dots[nj][2] = 0.0f;
                dots[nj][3] = 0.0f;
            }

            #pragma unroll
            for (uint32_t kstep = 0u; kstep < 8u; ++kstep) {
                const uint32_t c16_base = kstep * 2u;
                uint32_t b0[4], b1[4];
                const uint32_t bc0 = (c16_base + b_k_off) ^ (b_row_base0 & 7u);
                const uint32_t bc1 = (c16_base + b_k_off) ^ (b_row_base1 & 7u);
                nc_ldmatrix_x4(b0[0], b1[0], b0[1], b1[1], s_ik + b_row_base0 * 128u + (bc0 << 3u));
                nc_ldmatrix_x4(b0[2], b1[2], b0[3], b1[3], s_ik + b_row_base1 * 128u + (bc1 << 3u));

                uint32_t a0, a1, a2, a3;
                const uint32_t ac = (c16_base + a_k_off) ^ (a_row_base & 7u);
                nc_ldmatrix_x4(a0, a1, a2, a3, s_q + a_row_base * 128u + (ac << 3u));

                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    st_mma_m16n8k16_f16(
                        dots[nj][0], dots[nj][1], dots[nj][2], dots[nj][3],
                        a0, a1, a2, a3,
                        b0[nj], b1[nj],
                        dots[nj][0], dots[nj][1], dots[nj][2], dots[nj][3]
                    );
                }
            }

            // ReLU(dot * q_sc) * w = (q_sc * w) * ReLU(dot) since q_sc >= 0.
            const float qw_lo = s_q_sc[row_lo] * s_q_w[row_lo];
            const float qw_hi = s_q_sc[row_hi] * s_q_w[row_hi];
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                acc[nj][0] = fmaf(qw_lo, fmaxf(dots[nj][0], 0.0f), acc[nj][0]);
                acc[nj][1] = fmaf(qw_lo, fmaxf(dots[nj][1], 0.0f), acc[nj][1]);
                acc[nj][2] = fmaf(qw_hi, fmaxf(dots[nj][2], 0.0f), acc[nj][2]);
                acc[nj][3] = fmaf(qw_hi, fmaxf(dots[nj][3], 0.0f), acc[nj][3]);
            }
        }

        // Coalesced 32-bit ordered BF16 stores. Causal-masked positions -> 0x0000.
        const uint32_t rlo = r_half + row_lo;
        const uint32_t rhi = r_half + row_hi;
        const bool vlo = (rlo < rows) && (pos0 + rlo + 1u > topk);
        const bool vhi = (rhi < rows) && (pos0 + rhi + 1u > topk);
        const uint32_t pos_lo = pos0 + rlo;
        const uint32_t pos_hi = pos0 + rhi;
        if (vlo) {
            uint16_t* row_ptr = scores_scratch + static_cast<size_t>(rlo) * score_stride + key_base;
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                const uint32_t col = wn * 32u + nj * 8u + 2u * t;
                const uint32_t s0 = key_base + col;
                if (s0 < half_end) {
                    uint16_t u0 = (s0 <= pos_lo) ? nc_f32_to_ordered_bf16_u16(acc[nj][0]) : 0u;
                    uint16_t u1 = (s0 + 1u <= pos_lo) ? nc_f32_to_ordered_bf16_u16(acc[nj][1]) : 0u;
                    if (aligned_u32) {
                        uint32_t packed = static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16u);
                        asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(row_ptr + col), "r"(packed) : "memory");
                    } else {
                        row_ptr[col] = u0;
                        if (s0 + 1u < half_end) row_ptr[col + 1u] = u1;
                    }
                }
            }
        }
        if (vhi) {
            uint16_t* row_ptr = scores_scratch + static_cast<size_t>(rhi) * score_stride + key_base;
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                const uint32_t col = wn * 32u + nj * 8u + 2u * t;
                const uint32_t s0 = key_base + col;
                if (s0 < half_end) {
                    uint16_t u0 = (s0 <= pos_hi) ? nc_f32_to_ordered_bf16_u16(acc[nj][2]) : 0u;
                    uint16_t u1 = (s0 + 1u <= pos_hi) ? nc_f32_to_ordered_bf16_u16(acc[nj][3]) : 0u;
                    if (aligned_u32) {
                        uint32_t packed = static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16u);
                        asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(row_ptr + col), "r"(packed) : "memory");
                    } else {
                        row_ptr[col] = u0;
                        if (s0 + 1u < half_end) row_ptr[col + 1u] = u1;
                    }
                }
            }
        }
    }
}

// Wave 17A-alt: 64 query rows x 64 keys removed after A/B (64x128 beat it 1.49x).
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

// ===========================================================================
// Wave 11C: FP8 E4M3 DSA Lightning Indexer (`ik_cache` FP8 + per-token f32 `ik_scales`,
// 64-row CTA `m16n8k32` FP8 TC score, and 16-bit ordered BF16 scores + 2-pass radix topk).
// ===========================================================================

// Grid: (rows, 1, 1), Block: 256.
// Quantizes K & V `[rows, 256]` -> E4M3FN `[pool, 256]` + `fmaxf(amax / 448.0f, 1e-12f)` scales,
// AND LayerNorms `ik_raw [rows, 128]` -> FP8 E4M3FN `ik_cache [pool, 128]` + `ik_scales [pool]`.
extern "C" __global__ void smalltide_nemochonk_dsa_kv_store_fp8_f32(
    uint8_t* __restrict__ k_cache,
    float* __restrict__ k_scales,
    uint8_t* __restrict__ v_cache,
    float* __restrict__ v_scales,
    uint8_t* __restrict__ ik_cache,
    float* __restrict__ ik_scales,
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

    // Warp 0 concurrently LayerNorms `ik_raw[r, 0..128]` (4 floats per lane) and writes FP8 `ik_cache` + `ik_scales`.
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
        float4 y = make_float4(
            fmaf(iv.x * inv, lw.x, lb.x),
            fmaf(iv.y * inv, lw.y, lb.y),
            fmaf(iv.z * inv, lw.z, lb.z),
            fmaf(iv.w * inv, lw.w, lb.w)
        );
        float local_max = fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w)));
        float ik_amax = wave32_max(local_max);
        float ik_sc = fmaxf(ik_amax * (1.0f / 448.0f), 1e-12f);
        float ik_inv = 1.0f / ik_sc;
        if (lane == 0u) {
            ik_scales[phys_pos] = ik_sc;
        }
        uint32_t* dst8 = reinterpret_cast<uint32_t*>(ik_cache + static_cast<size_t>(phys_pos) * 128u) + lane;
        *dst8 = nc_pack_fp8x4_e4m3fn(y, ik_inv);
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

// Decode / small-batch path (`rows < 8`): reads FP8 `ik_cache` + `ik_scales`, writes ordered BF16 `uint16_t`.
// Grid: (ceil((pos0 + rows) / 32), rows, 1), Block: 256 (8 warps x 4 keys/warp = 32 keys/block).
extern "C" __global__ void smalltide_nemochonk_dsa_indexer_score_fp8_u16(
    uint16_t* __restrict__ scores_scratch,
    const float* __restrict__ q_idx,
    const float* __restrict__ w_idx_raw,
    const uint8_t* __restrict__ ik_cache,
    const float* __restrict__ ik_scales,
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

    uint16_t* dst = scores_scratch + static_cast<size_t>(r) * score_stride;
    for (uint32_t j = 0u; j < 4u; ++j) {
        uint32_t s = s_base + j;
        if (s > pos) break;
        uint32_t phys_s = nc_kv_phys(page_table, s);
        uint32_t kv8 = __ldg(reinterpret_cast<const uint32_t*>(ik_cache + static_cast<size_t>(phys_s) * 128u) + lane);
        float ik_sc = __ldg(ik_scales + phys_s);
        float4 fv = decode_fp8x4(kv8);

        float d0 = wave32_sum(fmaf(q0.x, fv.x, fmaf(q0.y, fv.y, fmaf(q0.z, fv.z, q0.w * fv.w))));
        float d1 = wave32_sum(fmaf(q1.x, fv.x, fmaf(q1.y, fv.y, fmaf(q1.z, fv.z, q1.w * fv.w))));
        float d2 = wave32_sum(fmaf(q2.x, fv.x, fmaf(q2.y, fv.y, fmaf(q2.z, fv.z, q2.w * fv.w))));
        float d3 = wave32_sum(fmaf(q3.x, fv.x, fmaf(q3.y, fv.y, fmaf(q3.z, fv.z, q3.w * fv.w))));

        if (lane == 0u) {
            float sc = ik_sc * fmaf(w0, fmaxf(d0, 0.0f), fmaf(w1, fmaxf(d1, 0.0f), fmaf(w2, fmaxf(d2, 0.0f), w3 * fmaxf(d3, 0.0f))));
            dst[s] = nc_f32_to_ordered_bf16_u16(sc);
        }
    }
}

// Prefill path (`rows >= 8`): 64 query rows x 128 keys per CTA (8x more `ik_cache` reuse than 8-row CTA!).
// Loads `ik_fp8[128, 128]` (16 KiB) + `ik_scales[128]` (512 B) ONCE into SMEM with XOR swizzle,
// then stages 1 head `h in 0..3` at a time (`q_fp8[64, 128]` = 8 KiB) -> 25 KiB total static SMEM.
// Uses native `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` on sm_89+ and writes coalesced
// 16-bit order-preserving BF16 scores (`0x0000` for masked causal positions `s > pos_r`).
// Grid: (ceil((pos0 + rows) / 128), ceil(rows / 64), 1), Block: 256 (8 warps = 2x4 warp tiles).
extern "C" __global__ __launch_bounds__(256, 2) void smalltide_nemochonk_dsa_indexer_score_mma_fp8_bf16sc(
    uint16_t* __restrict__ scores_scratch,
    const float* __restrict__ q_idx,
    const float* __restrict__ w_idx_raw,
    const uint8_t* __restrict__ ik_cache,
    const float* __restrict__ ik_scales,
    const uint32_t* __restrict__ page_table,
    uint32_t pos0,
    uint32_t rows,
    uint32_t score_stride,
    uint32_t topk
) {
    const uint32_t r0 = blockIdx.y * 64u;
    const uint32_t end = pos0 + min(rows, r0 + 64u);
    const uint32_t key_base = blockIdx.x * 128u;
    if (r0 >= rows || end <= topk || key_base >= end) return;

    __shared__ __align__(16) uint8_t s_ik_fp8[128u * 128u];
    __shared__ __align__(16) uint8_t s_q_fp8[64u * 128u];
    __shared__ float s_ik_sc[128u];
    __shared__ float s_q_sc[64u];
    __shared__ float s_q_w[64u];

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2u;
    const uint32_t t = lane & 3u;
    const uint32_t wr = wid >> 2u; // 0..1 -> 32 query rows/warp (2 x M16)
    const uint32_t wn = wid & 3u;  // 0..3 -> 32 keys/warp (4 x N8)
    const float inv_sqrt_512 = 0.04419417382415922f;

    // A 128-key tile starts on a multiple of 128, so it spans at most two 64-token pages.
    const uint32_t pg_idx = key_base >> 6u;
    const uint32_t page0 = (page_table != nullptr) ? __ldg(page_table + pg_idx) : pg_idx;
    const uint32_t page1 = (key_base + 64u < end)
        ? ((page_table != nullptr) ? __ldg(page_table + pg_idx + 1u) : (pg_idx + 1u))
        : page0;

    // Load `ik_fp8[128, 128]` into XOR-swizzled SMEM ONCE (4 x 128-bit loads/thread).
    uint4* s_ik_u4 = reinterpret_cast<uint4*>(s_ik_fp8);
    const uint4* ik_u4 = reinterpret_cast<const uint4*>(ik_cache);
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        uint32_t idx16 = tid + i * 256u;
        uint32_t k_local = idx16 >> 3u;
        uint32_t c16 = idx16 & 7u;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (key_base + k_local < end) {
            uint32_t phys = (((k_local < 64u) ? page0 : page1) << 6u) | (k_local & 63u);
            v = __ldg(ik_u4 + static_cast<size_t>(phys) * 8u + c16);
        }
        s_ik_u4[k_local * 8u + (c16 ^ (k_local & 7u))] = v;
    }
    if (tid < 128u) {
        if (key_base + tid < end) {
            uint32_t phys = (((tid < 64u) ? page0 : page1) << 6u) | (tid & 63u);
            s_ik_sc[tid] = __ldg(ik_scales + phys);
        } else {
            s_ik_sc[tid] = 0.0f;
        }
    }

    float acc[2][4][4];
    #pragma unroll
    for (int mr = 0; mr < 2; ++mr) {
        #pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            acc[mr][nj][0] = 0.0f;
            acc[mr][nj][1] = 0.0f;
            acc[mr][nj][2] = 0.0f;
            acc[mr][nj][3] = 0.0f;
        }
    }

    uint32_t* s_q_u32 = reinterpret_cast<uint32_t*>(s_q_fp8);
    #pragma unroll 1
    for (uint32_t h = 0u; h < 4u; ++h) {
        if (h > 0u) __syncthreads();

        // Load & quantize `q_idx[r0..r0+63, h, 0..127]` -> FP8 E4M3FN in XOR-swizzled SMEM.
        #pragma unroll 1
        for (uint32_t rr = wid; rr < 64u; rr += 8u) {
            uint32_t q_row = r0 + rr;
            float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (q_row < rows) {
                const float4* q4 = reinterpret_cast<const float4*>(
                    q_idx + (static_cast<size_t>(q_row) * 4u + h) * 128u
                );
                qv = __ldg(q4 + lane);
            }
            float qmax = wave32_max(fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w))));
            float qsc = fmaxf(qmax * (1.0f / 448.0f), 1e-12f);
            float qinv = 1.0f / qsc;
            uint32_t c16 = lane >> 2u;
            uint32_t sub = lane & 3u;
            s_q_u32[rr * 32u + ((c16 ^ (rr & 7u)) << 2u) + sub] = nc_pack_fp8x4_e4m3fn(qv, qinv);
            if (lane == 0u) {
                s_q_sc[rr] = (q_row < rows) ? qsc : 0.0f;
                s_q_w[rr] = (q_row < rows)
                    ? (__ldg(w_idx_raw + static_cast<size_t>(q_row) * 4u + h) * inv_sqrt_512)
                    : 0.0f;
            }
        }
        __syncthreads();

        float dots[2][4][4];
        #pragma unroll
        for (int mr = 0; mr < 2; ++mr) {
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                dots[mr][nj][0] = 0.0f;
                dots[mr][nj][1] = 0.0f;
                dots[mr][nj][2] = 0.0f;
                dots[mr][nj][3] = 0.0f;
            }
        }

#if __CUDA_ARCH__ >= 890
        #pragma unroll
        for (uint32_t kstep = 0u; kstep < 4u; ++kstep) {
            uint32_t b0[4], b1[4];
            #pragma unroll
            for (uint32_t jp = 0u; jp < 2u; ++jp) {
                uint32_t b_row = wn * 32u + jp * 16u + (lane & 7u) + ((lane >> 4u) << 3u);
                uint32_t b_c16 = (kstep * 2u + ((lane >> 3u) & 1u)) ^ (b_row & 7u);
                nc_ldmatrix_x4(
                    b0[jp * 2u], b1[jp * 2u], b0[jp * 2u + 1u], b1[jp * 2u + 1u],
                    s_ik_fp8 + b_row * 128u + (b_c16 << 4u)
                );
            }
            #pragma unroll
            for (int mr = 0; mr < 2; ++mr) {
                uint32_t a_row = wr * 32u + mr * 16u + (lane & 15u);
                uint32_t a_c16 = (kstep * 2u + (lane >> 4u)) ^ (a_row & 7u);
                uint32_t a0, a1, a2, a3;
                nc_ldmatrix_x4(a0, a1, a2, a3, s_q_fp8 + a_row * 128u + (a_c16 << 4u));
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(dots[mr][nj][0]), "=f"(dots[mr][nj][1]), "=f"(dots[mr][nj][2]), "=f"(dots[mr][nj][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                          "r"(b0[nj]), "r"(b1[nj]),
                          "f"(dots[mr][nj][0]), "f"(dots[mr][nj][1]), "f"(dots[mr][nj][2]), "f"(dots[mr][nj][3])
                    );
                }
            }
        }
#else
        // Pre-Ada fallback for compilation/safety (runtime gates FP8 IK to sm_89+).
        #pragma unroll
        for (int mr = 0; mr < 2; ++mr) {
            uint32_t rlo = wr * 32u + mr * 16u + g;
            uint32_t rhi = rlo + 8u;
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                uint32_t c0 = wn * 32u + nj * 8u + 2u * t;
                uint32_t c1 = c0 + 1u;
                float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
                for (uint32_t c16 = 0u; c16 < 8u; ++c16) {
                    const uint32_t* qlo = reinterpret_cast<const uint32_t*>(s_q_fp8 + rlo * 128u + ((c16 ^ (rlo & 7u)) << 4u));
                    const uint32_t* qhi = reinterpret_cast<const uint32_t*>(s_q_fp8 + rhi * 128u + ((c16 ^ (rhi & 7u)) << 4u));
                    const uint32_t* k0p = reinterpret_cast<const uint32_t*>(s_ik_fp8 + c0 * 128u + ((c16 ^ (c0 & 7u)) << 4u));
                    const uint32_t* k1p = reinterpret_cast<const uint32_t*>(s_ik_fp8 + c1 * 128u + ((c16 ^ (c1 & 7u)) << 4u));
                    for (uint32_t sub = 0u; sub < 4u; ++sub) {
                        float4 a0 = decode_fp8x4(qlo[sub]);
                        float4 a1 = decode_fp8x4(qhi[sub]);
                        float4 b0v = decode_fp8x4(k0p[sub]);
                        float4 b1v = decode_fp8x4(k1p[sub]);
                        s00 = fmaf(a0.x, b0v.x, fmaf(a0.y, b0v.y, fmaf(a0.z, b0v.z, fmaf(a0.w, b0v.w, s00))));
                        s01 = fmaf(a0.x, b1v.x, fmaf(a0.y, b1v.y, fmaf(a0.z, b1v.z, fmaf(a0.w, b1v.w, s01))));
                        s10 = fmaf(a1.x, b0v.x, fmaf(a1.y, b0v.y, fmaf(a1.z, b0v.z, fmaf(a1.w, b0v.w, s10))));
                        s11 = fmaf(a1.x, b1v.x, fmaf(a1.y, b1v.y, fmaf(a1.z, b1v.z, fmaf(a1.w, b1v.w, s11))));
                    }
                }
                dots[mr][nj][0] = s00; dots[mr][nj][1] = s01;
                dots[mr][nj][2] = s10; dots[mr][nj][3] = s11;
            }
        }
#endif

        // ReLU(dot * q_sc * ik_sc) * q_w = (q_sc * q_w * ik_sc) * ReLU(dot) since scales >= 0.
        #pragma unroll
        for (int mr = 0; mr < 2; ++mr) {
            const uint32_t row_lo = wr * 32u + mr * 16u + g;
            const uint32_t row_hi = row_lo + 8u;
            const float qw_lo = s_q_sc[row_lo] * s_q_w[row_lo];
            const float qw_hi = s_q_sc[row_hi] * s_q_w[row_hi];
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                const uint32_t col = wn * 32u + nj * 8u + 2u * t;
                const float ks0 = s_ik_sc[col];
                const float ks1 = s_ik_sc[col + 1u];
                acc[mr][nj][0] = fmaf(qw_lo * ks0, fmaxf(dots[mr][nj][0], 0.0f), acc[mr][nj][0]);
                acc[mr][nj][1] = fmaf(qw_lo * ks1, fmaxf(dots[mr][nj][1], 0.0f), acc[mr][nj][1]);
                acc[mr][nj][2] = fmaf(qw_hi * ks0, fmaxf(dots[mr][nj][2], 0.0f), acc[mr][nj][2]);
                acc[mr][nj][3] = fmaf(qw_hi * ks1, fmaxf(dots[mr][nj][3], 0.0f), acc[mr][nj][3]);
            }
        }
    }

    // Coalesced 32-bit (2x uint16_t ordered BF16) epilogue stores. Causal-masked positions -> 0x0000.
    #pragma unroll
    for (int mr = 0; mr < 2; ++mr) {
        const uint32_t rlo = r0 + wr * 32u + mr * 16u + g;
        const uint32_t rhi = rlo + 8u;
        const bool vlo = (rlo < rows) && (pos0 + rlo + 1u > topk);
        const bool vhi = (rhi < rows) && (pos0 + rhi + 1u > topk);
        const uint32_t pos_lo = pos0 + rlo;
        const uint32_t pos_hi = pos0 + rhi;
        if (vlo) {
            uint16_t* row_ptr = scores_scratch + static_cast<size_t>(rlo) * score_stride + key_base;
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                const uint32_t col = wn * 32u + nj * 8u + 2u * t;
                const uint32_t s0 = key_base + col;
                if (s0 < end) {
                    uint16_t u0 = (s0 <= pos_lo) ? nc_f32_to_ordered_bf16_u16(acc[mr][nj][0]) : 0u;
                    uint16_t u1 = (s0 + 1u <= pos_lo) ? nc_f32_to_ordered_bf16_u16(acc[mr][nj][1]) : 0u;
                    uint32_t packed = static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16u);
                    asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(row_ptr + col), "r"(packed) : "memory");
                }
            }
        }
        if (vhi) {
            uint16_t* row_ptr = scores_scratch + static_cast<size_t>(rhi) * score_stride + key_base;
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                const uint32_t col = wn * 32u + nj * 8u + 2u * t;
                const uint32_t s0 = key_base + col;
                if (s0 < end) {
                    uint16_t u0 = (s0 <= pos_hi) ? nc_f32_to_ordered_bf16_u16(acc[mr][nj][2]) : 0u;
                    uint16_t u1 = (s0 + 1u <= pos_hi) ? nc_f32_to_ordered_bf16_u16(acc[mr][nj][3]) : 0u;
                    uint32_t packed = static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16u);
                    asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(row_ptr + col), "r"(packed) : "memory");
                }
            }
        }
    }
}

// 2-pass vectorized radix top-k over 16-bit order-preserving BF16 scores (`uint16_t`).
// 2 histogram passes (shift=8, shift=0) + 1 final gather pass with 128-bit `uint4` loads
// (8 scores/load) -> 3.33x less DRAM than 5-pass FP32 `topk_1024_f32`.
extern "C" __global__ __launch_bounds__(1024) void smalltide_nemochonk_dsa_indexer_topk_1024_u16(
    uint32_t* __restrict__ topk_indices_out,
    const uint16_t* __restrict__ scores_scratch,
    uint32_t pos0,
    uint32_t rows,
    uint32_t score_stride,
    uint32_t topk
) {
    const uint32_t r = blockIdx.x;
    const uint32_t n = pos0 + r + 1u;
    if (r >= rows || topk == 0u || n <= topk) return;
    const uint16_t* sc = scores_scratch + static_cast<size_t>(r) * score_stride;
    uint32_t* dst = topk_indices_out + static_cast<size_t>(r) * topk;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(sc) & 15u) == 0u);
    const uint32_t n_vec = n >> 3u;
    const uint32_t tail_start = n_vec << 3u;

    __shared__ uint32_t hist[32][256];
    __shared__ uint32_t totals[8];
    __shared__ uint32_t prefix, remaining, greater, equal;
    if (tid == 0u) {
        prefix = 0u;
        remaining = topk;
        greater = equal = 0u;
    }

    // Pass 1: MSB byte (shift = 8). No prefix filter needed!
    #pragma unroll
    for (int b = 0; b < 256; b += 32) hist[warp][b + lane] = 0u;
    __syncthreads();
    if (aligned16) {
        const uint4* sc4 = reinterpret_cast<const uint4*>(sc);
        #pragma unroll 4
        for (uint32_t i = tid; i < n_vec; i += 1024u) {
            uint4 v = __ldg(sc4 + i);
            atomicAdd(&hist[warp][(v.x >> 8u) & 255u], 1u);
            atomicAdd(&hist[warp][(v.x >> 24u) & 255u], 1u);
            atomicAdd(&hist[warp][(v.y >> 8u) & 255u], 1u);
            atomicAdd(&hist[warp][(v.y >> 24u) & 255u], 1u);
            atomicAdd(&hist[warp][(v.z >> 8u) & 255u], 1u);
            atomicAdd(&hist[warp][(v.z >> 24u) & 255u], 1u);
            atomicAdd(&hist[warp][(v.w >> 8u) & 255u], 1u);
            atomicAdd(&hist[warp][(v.w >> 24u) & 255u], 1u);
        }
        for (uint32_t s = tail_start + tid; s < n; s += 1024u) {
            atomicAdd(&hist[warp][(static_cast<uint32_t>(__ldg(sc + s)) >> 8u) & 255u], 1u);
        }
    } else {
        #pragma unroll 4
        for (uint32_t s = tid; s < n; s += 1024u) {
            atomicAdd(&hist[warp][(static_cast<uint32_t>(__ldg(sc + s)) >> 8u) & 255u], 1u);
        }
    }
    __syncthreads();

    uint32_t target = remaining;
    uint32_t count = 0u, sum = 0u;
    if (tid < 256u) {
        #pragma unroll
        for (int w = 0; w < 32; ++w) count += hist[w][tid];
        sum = count;
        #pragma unroll
        for (int d = 1; d < 32; d *= 2) {
            uint32_t other = __shfl_down_sync(0xffffffffu, sum, d);
            if (lane + d < 32u) sum += other;
        }
        if (lane == 0u) totals[warp] = sum;
    }
    __syncthreads();
    if (tid < 256u) {
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (w > static_cast<int>(warp)) sum += totals[w];
        }
        if (sum >= target && sum - count < target) {
            prefix = tid << 8u;
            remaining = target - (sum - count);
        }
    }
    __syncthreads();

    // Pass 2: LSB byte (shift = 0) filtered by `hi = prefix >> 8`.
    const uint32_t hi = prefix >> 8u;
    target = remaining;
    #pragma unroll
    for (int b = 0; b < 256; b += 32) hist[warp][b + lane] = 0u;
    __syncthreads();
    if (aligned16) {
        const uint4* sc4 = reinterpret_cast<const uint4*>(sc);
        #pragma unroll 4
        for (uint32_t i = tid; i < n_vec; i += 1024u) {
            uint4 v = __ldg(sc4 + i);
            uint32_t k0 = v.x & 0xFFFFu, k1 = v.x >> 16u;
            uint32_t k2 = v.y & 0xFFFFu, k3 = v.y >> 16u;
            uint32_t k4 = v.z & 0xFFFFu, k5 = v.z >> 16u;
            uint32_t k6 = v.w & 0xFFFFu, k7 = v.w >> 16u;
            if ((k0 >> 8u) == hi) atomicAdd(&hist[warp][k0 & 255u], 1u);
            if ((k1 >> 8u) == hi) atomicAdd(&hist[warp][k1 & 255u], 1u);
            if ((k2 >> 8u) == hi) atomicAdd(&hist[warp][k2 & 255u], 1u);
            if ((k3 >> 8u) == hi) atomicAdd(&hist[warp][k3 & 255u], 1u);
            if ((k4 >> 8u) == hi) atomicAdd(&hist[warp][k4 & 255u], 1u);
            if ((k5 >> 8u) == hi) atomicAdd(&hist[warp][k5 & 255u], 1u);
            if ((k6 >> 8u) == hi) atomicAdd(&hist[warp][k6 & 255u], 1u);
            if ((k7 >> 8u) == hi) atomicAdd(&hist[warp][k7 & 255u], 1u);
        }
        for (uint32_t s = tail_start + tid; s < n; s += 1024u) {
            uint32_t k = __ldg(sc + s);
            if ((k >> 8u) == hi) atomicAdd(&hist[warp][k & 255u], 1u);
        }
    } else {
        #pragma unroll 4
        for (uint32_t s = tid; s < n; s += 1024u) {
            uint32_t k = __ldg(sc + s);
            if ((k >> 8u) == hi) atomicAdd(&hist[warp][k & 255u], 1u);
        }
    }
    __syncthreads();

    count = 0u;
    sum = 0u;
    if (tid < 256u) {
        #pragma unroll
        for (int w = 0; w < 32; ++w) count += hist[w][tid];
        sum = count;
        #pragma unroll
        for (int d = 1; d < 32; d *= 2) {
            uint32_t other = __shfl_down_sync(0xffffffffu, sum, d);
            if (lane + d < 32u) sum += other;
        }
        if (lane == 0u) totals[warp] = sum;
    }
    __syncthreads();
    if (tid < 256u) {
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (w > static_cast<int>(warp)) sum += totals[w];
        }
        if (sum >= target && sum - count < target) {
            prefix = (hi << 8u) | tid;
            remaining = target - (sum - count);
        }
    }
    __syncthreads();

    // Pass 3: Vectorized final gather into disjoint `greater` and `equal` ranges.
    const uint32_t threshold = prefix;
    const uint32_t split = topk - remaining;
    if (aligned16) {
        const uint4* sc4 = reinterpret_cast<const uint4*>(sc);
        #pragma unroll 4
        for (uint32_t i = tid; i < n_vec; i += 1024u) {
            uint4 v = __ldg(sc4 + i);
            uint32_t base = i << 3u;
            uint32_t ks[8] = {
                v.x & 0xFFFFu, v.x >> 16u, v.y & 0xFFFFu, v.y >> 16u,
                v.z & 0xFFFFu, v.z >> 16u, v.w & 0xFFFFu, v.w >> 16u
            };
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                uint32_t k = ks[e];
                if (k > threshold) {
                    dst[atomicAdd(&greater, 1u)] = base + static_cast<uint32_t>(e);
                } else if (k == threshold) {
                    uint32_t idx = split + atomicAdd(&equal, 1u);
                    if (idx < topk) dst[idx] = base + static_cast<uint32_t>(e);
                }
            }
        }
        for (uint32_t s = tail_start + tid; s < n; s += 1024u) {
            uint32_t k = __ldg(sc + s);
            if (k > threshold) {
                dst[atomicAdd(&greater, 1u)] = s;
            } else if (k == threshold) {
                uint32_t idx = split + atomicAdd(&equal, 1u);
                if (idx < topk) dst[idx] = s;
            }
        }
    } else {
        #pragma unroll 4
        for (uint32_t s = tid; s < n; s += 1024u) {
            uint32_t k = __ldg(sc + s);
            if (k > threshold) {
                dst[atomicAdd(&greater, 1u)] = s;
            } else if (k == threshold) {
                uint32_t idx = split + atomicAdd(&equal, 1u);
                if (idx < topk) dst[idx] = s;
            }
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

    // Static SMEM = 43,712 B (42.7 KB < 48 KB): double-buffered K/V + Q in registers -> 3 barriers/tile (half of 6)!
    __shared__ __align__(16) uint16_t s_kv[2][32][256 + 8];
    __shared__ uint32_t s_phys[32];
    __shared__ float s_ksc[32];
    __shared__ float s_part[4][16][32];
    __shared__ uint16_t s_p[16][32 + 8];
    __shared__ float s_rmax[16];
    __shared__ float s_rsum[16];
    __shared__ float s_alpha[16];

    uint32_t k_off_lo = t_grp << 1;
    uint32_t k_off_hi = k_off_lo + 8u;
    uint32_t sc_c0 = t_grp << 1;
    uint32_t sc_c1 = sc_c0 + 1u;
    uint32_t sc_c2 = sc_c0 + 8u;
    uint32_t sc_c3 = sc_c2 + 1u;

    // Hoist Q[r, h_base..+16, d_base..+64] directly into 16 FP16x2 registers (zero s_q SMEM!).
    uint32_t qa[4][4];
    {
        uint32_t q_row_lo = h_base + g;
        uint32_t q_row_hi = q_row_lo + 8u;
        const float* q_lo_ptr = (q_row_lo < n_q_heads) ? (q + (static_cast<size_t>(r) * n_q_heads + q_row_lo) * 256u) : nullptr;
        const float* q_hi_ptr = (q_row_hi < n_q_heads) ? (q + (static_cast<size_t>(r) * n_q_heads + q_row_hi) * 256u) : nullptr;
        auto load_f16x2 = [&](const float* p, uint32_t col) -> uint32_t {
            if (!p) return 0u;
            float2 v = __ldg(reinterpret_cast<const float2*>(p + col));
            return pack_f16x2_rn(fminf(fmaxf(v.x, -65504.0f), 65504.0f), fminf(fmaxf(v.y, -65504.0f), 65504.0f));
        };
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            uint32_t kl = d_base + (ks << 4) + k_off_lo;
            uint32_t kh = d_base + (ks << 4) + k_off_hi;
            qa[ks][0] = load_f16x2(q_lo_ptr, kl);
            qa[ks][1] = load_f16x2(q_hi_ptr, kl);
            qa[ks][2] = load_f16x2(q_lo_ptr, kh);
            qa[ks][3] = load_f16x2(q_hi_ptr, kh);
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

    uint32_t kv_row = tid >> 2;
    uint32_t kv_col0 = (tid & 3u) * 64u;
    uint32_t ld_mat = lane >> 3;
    uint32_t ld_row = lane & 7u;
    uint32_t ldm_k_r = (ld_mat >> 1) * 8u + ld_row;
    uint32_t ldm_k_c = (ld_mat & 1u) * 8u;
    uint32_t ldm_v_r = (ld_mat & 1u) * 8u + ld_row;
    uint32_t ldm_v_c = (ld_mat >> 1) * 8u;

    for (uint32_t kt = tile_start; kt < tile_end; ++kt) {
        uint32_t i0 = kt << 5;
        uint32_t kv_ki = i0 + kv_row;
        uint32_t phys = 0xFFFFFFFFu;
        float ksc_r = 0.0f;
        float vsc_r = 0.0f;
        if (kv_ki < n_keys) {
            uint32_t kv_pos = is_sparse ? topk_row[kv_ki] : kv_ki;
            phys = nc_kv_phys(page_table, kv_pos);
            ksc_r = __ldg(k_scales + phys);
            vsc_r = __ldg(v_scales + phys);
        }
        if ((tid & 3u) == 0u) {
            s_phys[kv_row] = phys;
            s_ksc[kv_row] = ksc_r;
        }

        // Prefetch raw FP8 V tokens into registers so DRAM latency overlaps K decode + Q@K^T!
        uint4 v_raw[4];
        {
            uint2* dst2 = reinterpret_cast<uint2*>(&s_kv[0][kv_row][kv_col0]);
            if (phys == 0xFFFFFFFFu) {
                uint2 z = make_uint2(0u, 0u);
                #pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) dst2[i] = z;
            } else {
                const uint4* ksrc4 = reinterpret_cast<const uint4*>(k_cache + static_cast<size_t>(phys) * 256u + kv_col0);
                const uint4* vsrc4 = reinterpret_cast<const uint4*>(v_cache + static_cast<size_t>(phys) * 256u + kv_col0);
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) v_raw[i] = __ldg(vsrc4 + i);
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    uint4 w = __ldg(ksrc4 + i);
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
        // Barrier 1/3: s_kv[0] (K), s_phys, s_ksc ready; prior tile's P@V finished reading s_kv[1]!
        __syncthreads();

        // Q @ K^T for warp's 64 head dims across 2 N-tiles (keys 0..15, 16..31) using Q regs + `ldmatrix.x4`!
        MmaTile16x16 s_tile0 = mma_zero();
        MmaTile16x16 s_tile1 = mma_zero();
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            uint32_t col = d_base + (ks << 4) + ldm_k_c;
            uint32_t b0_lo0, b1_lo0, b0_hi0, b1_hi0;
            nc_ldmatrix_x4(b0_lo0, b1_lo0, b0_hi0, b1_hi0, &s_kv[0][ldm_k_r][col]);
            st_mma_16x16x16_f16(s_tile0, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3],
                                b0_lo0, b1_lo0, b0_hi0, b1_hi0);

            uint32_t b0_lo1, b1_lo1, b0_hi1, b1_hi1;
            nc_ldmatrix_x4(b0_lo1, b1_lo1, b0_hi1, b1_hi1, &s_kv[0][16u + ldm_k_r][col]);
            st_mma_16x16x16_f16(s_tile1, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3],
                                b0_lo1, b1_lo1, b0_hi1, b1_hi1);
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

        // Decode prefetched V tokens (FP8 -> half2 * hvsc directly!) into s_kv[1] before Barrier 2.
        {
            uint2* dst2 = reinterpret_cast<uint2*>(&s_kv[1][kv_row][kv_col0]);
            if (phys == 0xFFFFFFFFu) {
                uint2 z = make_uint2(0u, 0u);
                #pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) dst2[i] = z;
            } else {
                half2 hvsc = __float2half2_rn(vsc_r);
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    uint32_t ww[4] = {v_raw[i].x, v_raw[i].y, v_raw[i].z, v_raw[i].w};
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
        // Barrier 2/3: s_part AND s_kv[1] (V) ready; all warps finished reading s_kv[0] (K)!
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
        // Barrier 3/3: s_p and s_alpha ready (s_kv[1] already ready from Barrier 2!).
        __syncthreads();

        // Rescale O and compute P @ V over 2 K-tiles (keys 0..15, 16..31) with hardware `ldmatrix.x4.trans`!
        float al_a = s_alpha[g];
        float al_b = s_alpha[g + 8u];
        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            o_acc[nt].v[0] *= al_a; o_acc[nt].v[1] *= al_a; o_acc[nt].v[4] *= al_a; o_acc[nt].v[5] *= al_a;
            o_acc[nt].v[2] *= al_b; o_acc[nt].v[3] *= al_b; o_acc[nt].v[6] *= al_b; o_acc[nt].v[7] *= al_b;
        }
        for (uint32_t kp = 0u; kp < 32u; kp += 16u) {
            uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[g][kp + k_off_lo]);
            uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8u][kp + k_off_lo]);
            uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[g][kp + k_off_hi]);
            uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8u][kp + k_off_hi]);
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                uint32_t col_base = d_base + (nt << 4);
                uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
                nc_ldmatrix_x4_trans(b0_lo, b1_lo, b0_hi, b1_hi, &s_kv[1][kp + ldm_v_r][col_base + ldm_v_c]);
                st_mma_16x16x16_f16(o_acc[nt], pa0, pa1, pa2, pa3, b0_lo, b1_lo, b0_hi, b1_hi);
            }
        }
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
// 4b. Wave 11D-1 Multi-Lane Batched Speculative Verify Kernels (B <= 8)
// ---------------------------------------------------------------------------
#ifndef SMALLTIDE_NC_U32_BATCH8_DEFINED
#define SMALLTIDE_NC_U32_BATCH8_DEFINED
struct NcU32Batch8 {
    uint32_t v[8];
};
#endif

// Constant-index selectors prevent nvcc/ptxas from spilling by-value param structs to local stack!
__device__ __forceinline__ uint64_t nc_ptr_batch8_get(const NcPtrBatch8& a, uint32_t b) {
    switch (b) {
        case 0u: return a.ptr[0];
        case 1u: return a.ptr[1];
        case 2u: return a.ptr[2];
        case 3u: return a.ptr[3];
        case 4u: return a.ptr[4];
        case 5u: return a.ptr[5];
        case 6u: return a.ptr[6];
        default: return a.ptr[7];
    }
}

__device__ __forceinline__ uint32_t nc_u32_batch8_get(const NcU32Batch8& a, uint32_t b) {
    switch (b) {
        case 0u: return a.v[0];
        case 1u: return a.v[1];
        case 2u: return a.v[2];
        case 3u: return a.v[3];
        case 4u: return a.v[4];
        case 5u: return a.v[5];
        case 6u: return a.v[6];
        default: return a.v[7];
    }
}

// Batched multi-row causal depthwise conv1d (`k=4, d=1`) + SiLU across `batch_size <= 8` lanes.
// Exact bit-for-bit match to looping `smalltide_qwen4_gdn_conv1d_silu_f32` per lane.
// Grid: ((dim + 255)/256, batch_size, 1), Block: 256.
extern "C" __global__ void smalltide_nemochonk_gdn_conv1d_silu_verify_batch_f32(
    NcPtrBatch8 outs,
    NcPtrBatch8 states,
    NcPtrBatch8 hists,
    const float* __restrict__ x,
    const float* __restrict__ weight,
    NcU32Batch8 row_starts,
    NcU32Batch8 w_rows,
    uint32_t dim,
    uint32_t batch_size
) {
    uint32_t b = blockIdx.y;
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch_size || c >= dim) return;

    float4 w = reinterpret_cast<const float4*>(weight)[c];
    st_pdl_wait();

    float* out = reinterpret_cast<float*>(nc_ptr_batch8_get(outs, b));
    float* state = reinterpret_cast<float*>(nc_ptr_batch8_get(states, b));
    float* hist = reinterpret_cast<float*>(nc_ptr_batch8_get(hists, b));
    uint32_t r0 = nc_u32_batch8_get(row_starts, b);
    uint32_t rows = nc_u32_batch8_get(w_rows, b);

    float s0 = state[0u * dim + c];
    float s1 = state[1u * dim + c];
    float s2 = state[2u * dim + c];
    if (hist != nullptr) {
        hist[0u * dim + c] = s0;
        hist[1u * dim + c] = s1;
        hist[2u * dim + c] = s2;
    }

    for (uint32_t r = 0u; r < rows; ++r) {
        size_t xoff = static_cast<size_t>(r0 + r) * dim + c;
        size_t ooff = static_cast<size_t>(r) * dim + c;
        float xv = x[xoff];
        if (hist != nullptr) hist[static_cast<size_t>(3u + r) * dim + c] = xv;
        float y = fmaf(s0, w.x, fmaf(s1, w.y, fmaf(s2, w.z, xv * w.w)));
        out[ooff] = y / (1.0f + expf(-y));
        s0 = s1;
        s1 = s2;
        s2 = xv;
    }
    state[0u * dim + c] = s0;
    state[1u * dim + c] = s1;
    state[2u * dim + c] = s2;
}

// Batched multi-row GDP recurrence across `batch_size <= 8` lanes (snapshot `state_in -> state_out`).
// Exact bit-for-bit match to looping `smalltide_nemochonk_gdp_recurrent_f32` per lane.
// Grid: (num_heads, 8, batch_size), Block: 64.
extern "C" __global__ void smalltide_nemochonk_gdp_recurrent_verify_batch_f32(
    float* __restrict__ out,
    NcPtrBatch8 states_out,
    NcPtrBatch8 states_in,
    NcPtrBatch8 qkv_convs,
    NcPtrBatch8 a_raws,
    NcPtrBatch8 b_raws,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    NcU32Batch8 row_starts,
    NcU32Batch8 w_rows,
    uint32_t num_heads,
    uint32_t num_householder,
    float decay_lower_bound,
    uint32_t batch_size
) {
    uint32_t h = blockIdx.x;
    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t v0 = blockIdx.y * 8u + wid * 4u;
    uint32_t b = blockIdx.z;
    if (b >= batch_size || h >= num_heads || v0 + 3u >= 64u) return;

    float a_log_exp = expf(a_log[h]);
    float dt_b = dt_bias[h];
    st_pdl_wait();

    const float4* sin4 = reinterpret_cast<const float4*>(nc_ptr_batch8_get(states_in, b));
    size_t head_v0 = static_cast<size_t>(h) * 64u + v0;
    float4 s0 = st_ld_cs_f4(sin4 + (head_v0 + 0u) * 32u + lane);
    float4 s1 = st_ld_cs_f4(sin4 + (head_v0 + 1u) * 32u + lane);
    float4 s2 = st_ld_cs_f4(sin4 + (head_v0 + 2u) * 32u + lane);
    float4 s3 = st_ld_cs_f4(sin4 + (head_v0 + 3u) * 32u + lane);

    const float* qkv_conv = reinterpret_cast<const float*>(nc_ptr_batch8_get(qkv_convs, b));
    const float* a_raw = reinterpret_cast<const float*>(nc_ptr_batch8_get(a_raws, b));
    const float* b_raw = reinterpret_cast<const float*>(nc_ptr_batch8_get(b_raws, b));
    uint32_t r0 = nc_u32_batch8_get(row_starts, b);
    uint32_t rows = nc_u32_batch8_get(w_rows, b);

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
            float* dst = out + (static_cast<size_t>(r0 + t) * num_heads + h) * 64u + v0;
            dst[0] = o0;
            dst[1] = o1;
            dst[2] = o2;
            dst[3] = o3;
        }
    }

    float4* sout4 = reinterpret_cast<float4*>(nc_ptr_batch8_get(states_out, b));
    st_st_cs_f4(sout4 + (head_v0 + 0u) * 32u + lane, s0);
    st_st_cs_f4(sout4 + (head_v0 + 1u) * 32u + lane, s1);
    st_st_cs_f4(sout4 + (head_v0 + 2u) * 32u + lane, s2);
    st_st_cs_f4(sout4 + (head_v0 + 3u) * 32u + lane, s3);
}

// Batched FP8 DSA KV + FP8 Indexer Key store across `batch_size <= 8` lanes.
// Exact bit-for-bit match to looping `smalltide_nemochonk_dsa_kv_store_fp8_f32` per lane.
// Grid: (max_w_rows, batch_size, 1), Block: 256.
extern "C" __global__ void smalltide_nemochonk_dsa_kv_store_fp8_verify_batch_f32(
    uint8_t* __restrict__ k_cache,
    float* __restrict__ k_scales,
    uint8_t* __restrict__ v_cache,
    float* __restrict__ v_scales,
    uint8_t* __restrict__ ik_cache,
    float* __restrict__ ik_scales,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ ik_raw,
    const float* __restrict__ k_ln_w,
    const float* __restrict__ k_ln_b,
    NcPtrBatch8 page_tables,
    NcU32Batch8 pos_starts,
    NcU32Batch8 row_starts,
    NcU32Batch8 w_rows,
    uint32_t max_w_rows,
    uint32_t batch_size,
    float ln_eps
) {
    uint32_t r = blockIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t tid = threadIdx.x;
    if (b >= batch_size || r >= max_w_rows || r >= nc_u32_batch8_get(w_rows, b) || tid >= 256u) return;
    st_pdl_wait();

    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t pos = nc_u32_batch8_get(pos_starts, b) + r;
    uint32_t row_global = nc_u32_batch8_get(row_starts, b) + r;
    const uint32_t* page_table = reinterpret_cast<const uint32_t*>(nc_ptr_batch8_get(page_tables, b));
    uint32_t phys_pos = nc_kv_phys(page_table, pos);

    float kv = k_in[static_cast<size_t>(row_global) * 256u + tid];
    float vv = v_in[static_cast<size_t>(row_global) * 256u + tid];

    __shared__ float s_kmax[8], s_vmax[8];
    __shared__ float s_kinv, s_vinv;
    float km = wave32_max(fabsf(kv));
    float vm = wave32_max(fabsf(vv));
    if (lane == 0u) {
        s_kmax[wid] = km;
        s_vmax[wid] = vm;
    }

    if (wid == 0u) {
        const float4* ik4 = reinterpret_cast<const float4*>(ik_raw + static_cast<size_t>(row_global) * 128u);
        const float4* lw4 = reinterpret_cast<const float4*>(k_ln_w);
        const float4* lb4 = reinterpret_cast<const float4*>(k_ln_b);
        float4 iv = __ldg(ik4 + lane);
        float mean = wave32_sum((iv.x + iv.y) + (iv.z + iv.w)) * (1.0f / 128.0f);
        iv.x -= mean; iv.y -= mean; iv.z -= mean; iv.w -= mean;
        float var = wave32_sum(fmaf(iv.x, iv.x, fmaf(iv.y, iv.y, fmaf(iv.z, iv.z, iv.w * iv.w)))) * (1.0f / 128.0f);
        float inv = rsqrtf(var + ln_eps);
        float4 lw = __ldg(lw4 + lane);
        float4 lb = __ldg(lb4 + lane);
        float4 y = make_float4(
            fmaf(iv.x * inv, lw.x, lb.x),
            fmaf(iv.y * inv, lw.y, lb.y),
            fmaf(iv.z * inv, lw.z, lb.z),
            fmaf(iv.w * inv, lw.w, lb.w)
        );
        float local_max = fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w)));
        float ik_amax = wave32_max(local_max);
        float ik_sc = fmaxf(ik_amax * (1.0f / 448.0f), 1e-12f);
        float ik_inv = 1.0f / ik_sc;
        if (lane == 0u) {
            ik_scales[phys_pos] = ik_sc;
        }
        uint32_t* dst8 = reinterpret_cast<uint32_t*>(ik_cache + static_cast<size_t>(phys_pos) * 128u) + lane;
        *dst8 = nc_pack_fp8x4_e4m3fn(y, ik_inv);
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

// Batched Sparse/Dense NoPE MQA Attention across `batch_size <= 8` lanes with heterogeneous
// `w_rows`, `pos_start`, and per-lane `num_splits <= max_splits`.
// Exact bit-for-bit match to looping `smalltide_nemochonk_dsa_mqa_attn_wmma_f32` per lane.
// Grid: (max_w_rows, n_q_heads / 16, batch_size * max_splits), Block: 128.
extern "C" __global__ void smalltide_nemochonk_dsa_mqa_attn_wmma_verify_batch_f32(
    float* __restrict__ out,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_cache,
    const float* __restrict__ v_scales,
    NcPtrBatch8 page_tables,
    NcPtrBatch8 topk_ptrs,
    NcU32Batch8 pos_starts,
    NcU32Batch8 row_starts,
    NcU32Batch8 w_rows,
    NcU32Batch8 num_splits_arr,
    uint32_t n_q_heads,
    uint32_t topk,
    uint32_t max_w_rows,
    uint32_t max_splits,
    uint32_t batch_size
) {
    st_pdl_wait();
    uint32_t r = blockIdx.x;
    uint32_t h_base = blockIdx.y * 16u;
    uint32_t b = blockIdx.z / max_splits;
    uint32_t sp = blockIdx.z - b * max_splits;
    if (b >= batch_size || r >= max_w_rows || r >= nc_u32_batch8_get(w_rows, b) || h_base >= n_q_heads) return;
    uint32_t lane_ns = nc_u32_batch8_get(num_splits_arr, b);
    if (sp >= lane_ns) return;

    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t g = lane >> 2;
    uint32_t t_grp = lane & 3u;
    uint32_t d_base = wid * 64u;

    uint32_t row_global = nc_u32_batch8_get(row_starts, b) + r;
    uint32_t pos = nc_u32_batch8_get(pos_starts, b) + r;
    const uint32_t* page_table = reinterpret_cast<const uint32_t*>(nc_ptr_batch8_get(page_tables, b));
    const uint32_t* lane_topk = reinterpret_cast<const uint32_t*>(nc_ptr_batch8_get(topk_ptrs, b));
    bool is_sparse = (lane_topk != nullptr) && (pos + 1u > topk);
    uint32_t n_keys = is_sparse ? topk : (pos + 1u);
    uint32_t n_tiles = (n_keys + 31u) >> 5;
    uint32_t tiles_per_sp = (n_tiles + lane_ns - 1u) / lane_ns;
    uint32_t tile_start = sp * tiles_per_sp;
    uint32_t tile_end = min(tile_start + tiles_per_sp, n_tiles);

    if (tile_start >= tile_end) {
        if (lane_ns > 1u && tid < 16u && (h_base + tid) < n_q_heads) {
            size_t pidx = (static_cast<size_t>(row_global) * n_q_heads + (h_base + tid)) * max_splits + sp;
            part_m[pidx] = -3.4028234e38f;
            part_l[pidx] = 0.0f;
        }
        return;
    }

    __shared__ __align__(16) uint16_t s_kv[2][32][256 + 8];
    __shared__ uint32_t s_phys[32];
    __shared__ float s_ksc[32];
    __shared__ float s_part[4][16][32];
    __shared__ uint16_t s_p[16][32 + 8];
    __shared__ float s_rmax[16];
    __shared__ float s_rsum[16];
    __shared__ float s_alpha[16];

    uint32_t k_off_lo = t_grp << 1;
    uint32_t k_off_hi = k_off_lo + 8u;
    uint32_t sc_c0 = t_grp << 1;
    uint32_t sc_c1 = sc_c0 + 1u;
    uint32_t sc_c2 = sc_c0 + 8u;
    uint32_t sc_c3 = sc_c2 + 1u;

    uint32_t qa[4][4];
    {
        uint32_t q_row_lo = h_base + g;
        uint32_t q_row_hi = q_row_lo + 8u;
        const float* q_lo_ptr = (q_row_lo < n_q_heads) ? (q + (static_cast<size_t>(row_global) * n_q_heads + q_row_lo) * 256u) : nullptr;
        const float* q_hi_ptr = (q_row_hi < n_q_heads) ? (q + (static_cast<size_t>(row_global) * n_q_heads + q_row_hi) * 256u) : nullptr;
        auto load_f16x2 = [&](const float* p, uint32_t col) -> uint32_t {
            if (!p) return 0u;
            float2 v = __ldg(reinterpret_cast<const float2*>(p + col));
            return pack_f16x2_rn(fminf(fmaxf(v.x, -65504.0f), 65504.0f), fminf(fmaxf(v.y, -65504.0f), 65504.0f));
        };
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            uint32_t kl = d_base + (ks << 4) + k_off_lo;
            uint32_t kh = d_base + (ks << 4) + k_off_hi;
            qa[ks][0] = load_f16x2(q_lo_ptr, kl);
            qa[ks][1] = load_f16x2(q_hi_ptr, kl);
            qa[ks][2] = load_f16x2(q_lo_ptr, kh);
            qa[ks][3] = load_f16x2(q_hi_ptr, kh);
        }
    }
    if (tid < 16u) {
        s_rmax[tid] = -3.4028234e38f;
        s_rsum[tid] = 0.0f;
    }

    MmaTile16x16 o_acc[4];
    #pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) o_acc[nt] = mma_zero();

    const uint32_t* topk_row = is_sparse ? (lane_topk + static_cast<size_t>(r) * topk) : nullptr;

    uint32_t kv_row = tid >> 2;
    uint32_t kv_col0 = (tid & 3u) * 64u;
    uint32_t ld_mat = lane >> 3;
    uint32_t ld_row = lane & 7u;
    uint32_t ldm_k_r = (ld_mat >> 1) * 8u + ld_row;
    uint32_t ldm_k_c = (ld_mat & 1u) * 8u;
    uint32_t ldm_v_r = (ld_mat & 1u) * 8u + ld_row;
    uint32_t ldm_v_c = (ld_mat >> 1) * 8u;

    for (uint32_t kt = tile_start; kt < tile_end; ++kt) {
        uint32_t i0 = kt << 5;
        uint32_t kv_ki = i0 + kv_row;
        uint32_t phys = 0xFFFFFFFFu;
        float ksc_r = 0.0f;
        float vsc_r = 0.0f;
        if (kv_ki < n_keys) {
            uint32_t kv_pos = is_sparse ? topk_row[kv_ki] : kv_ki;
            phys = nc_kv_phys(page_table, kv_pos);
            ksc_r = __ldg(k_scales + phys);
            vsc_r = __ldg(v_scales + phys);
        }
        if ((tid & 3u) == 0u) {
            s_phys[kv_row] = phys;
            s_ksc[kv_row] = ksc_r;
        }

        uint4 v_raw[4];
        {
            uint2* dst2 = reinterpret_cast<uint2*>(&s_kv[0][kv_row][kv_col0]);
            if (phys == 0xFFFFFFFFu) {
                uint2 z = make_uint2(0u, 0u);
                #pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) dst2[i] = z;
            } else {
                const uint4* ksrc4 = reinterpret_cast<const uint4*>(k_cache + static_cast<size_t>(phys) * 256u + kv_col0);
                const uint4* vsrc4 = reinterpret_cast<const uint4*>(v_cache + static_cast<size_t>(phys) * 256u + kv_col0);
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) v_raw[i] = __ldg(vsrc4 + i);
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    uint4 w = __ldg(ksrc4 + i);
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

        MmaTile16x16 s_tile0 = mma_zero();
        MmaTile16x16 s_tile1 = mma_zero();
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            uint32_t col = d_base + (ks << 4) + ldm_k_c;
            uint32_t b0_lo0, b1_lo0, b0_hi0, b1_hi0;
            nc_ldmatrix_x4(b0_lo0, b1_lo0, b0_hi0, b1_hi0, &s_kv[0][ldm_k_r][col]);
            st_mma_16x16x16_f16(s_tile0, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3],
                                b0_lo0, b1_lo0, b0_hi0, b1_hi0);

            uint32_t b0_lo1, b1_lo1, b0_hi1, b1_hi1;
            nc_ldmatrix_x4(b0_lo1, b1_lo1, b0_hi1, b1_hi1, &s_kv[0][16u + ldm_k_r][col]);
            st_mma_16x16x16_f16(s_tile1, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3],
                                b0_lo1, b1_lo1, b0_hi1, b1_hi1);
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

        {
            uint2* dst2 = reinterpret_cast<uint2*>(&s_kv[1][kv_row][kv_col0]);
            if (phys == 0xFFFFFFFFu) {
                uint2 z = make_uint2(0u, 0u);
                #pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) dst2[i] = z;
            } else {
                half2 hvsc = __float2half2_rn(vsc_r);
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    uint32_t ww[4] = {v_raw[i].x, v_raw[i].y, v_raw[i].z, v_raw[i].w};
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

        float al_a = s_alpha[g];
        float al_b = s_alpha[g + 8u];
        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            o_acc[nt].v[0] *= al_a; o_acc[nt].v[1] *= al_a; o_acc[nt].v[4] *= al_a; o_acc[nt].v[5] *= al_a;
            o_acc[nt].v[2] *= al_b; o_acc[nt].v[3] *= al_b; o_acc[nt].v[6] *= al_b; o_acc[nt].v[7] *= al_b;
        }
        for (uint32_t kp = 0u; kp < 32u; kp += 16u) {
            uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[g][kp + k_off_lo]);
            uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8u][kp + k_off_lo]);
            uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[g][kp + k_off_hi]);
            uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8u][kp + k_off_hi]);
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                uint32_t col_base = d_base + (nt << 4);
                uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
                nc_ldmatrix_x4_trans(b0_lo, b1_lo, b0_hi, b1_hi, &s_kv[1][kp + ldm_v_r][col_base + ldm_v_c]);
                st_mma_16x16x16_f16(o_acc[nt], pa0, pa1, pa2, pa3, b0_lo, b1_lo, b0_hi, b1_hi);
            }
        }
    }

    if (lane_ns > 1u) {
        if (tid < 16u && (h_base + tid) < n_q_heads) {
            size_t pidx = (static_cast<size_t>(row_global) * n_q_heads + (h_base + tid)) * max_splits + sp;
            part_m[pidx] = s_rmax[tid];
            part_l[pidx] = s_rsum[tid];
        }
        if ((h_base + g) < n_q_heads) {
            size_t pidx = (static_cast<size_t>(row_global) * n_q_heads + (h_base + g)) * max_splits + sp;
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
            size_t pidx = (static_cast<size_t>(row_global) * n_q_heads + (h_base + g + 8u)) * max_splits + sp;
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
            float* dst_a = out + (static_cast<size_t>(row_global) * n_q_heads + (h_base + g)) * 256u + d_base;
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
            float* dst_b = out + (static_cast<size_t>(row_global) * n_q_heads + (h_base + g + 8u)) * 256u + d_base;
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

// Batched split-KV reduce across `batch_size <= 8` lanes (skips lanes with `lane_ns <= 1`).
// Exact bit-for-bit match to looping `smalltide_nemochonk_dsa_mqa_attn_reduce_f32` per lane.
// Grid: (n_q_heads, max_w_rows, batch_size), Block: 64.
extern "C" __global__ void smalltide_nemochonk_dsa_mqa_attn_reduce_verify_batch_f32(
    float* __restrict__ out,
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    NcU32Batch8 row_starts,
    NcU32Batch8 w_rows,
    NcU32Batch8 num_splits_arr,
    uint32_t n_q_heads,
    uint32_t max_w_rows,
    uint32_t max_splits,
    uint32_t batch_size
) {
    uint32_t h = blockIdx.x;
    uint32_t r = blockIdx.y;
    uint32_t b = blockIdx.z;
    uint32_t tid = threadIdx.x;
    if (b >= batch_size || h >= n_q_heads || r >= max_w_rows || r >= nc_u32_batch8_get(w_rows, b) || tid >= 64u) return;
    uint32_t lane_ns = nc_u32_batch8_get(num_splits_arr, b);
    if (lane_ns <= 1u) return;
    st_pdl_wait();

    __shared__ float s_sc[128];
    __shared__ float s_inv;

    uint32_t row_global = nc_u32_batch8_get(row_starts, b) + r;
    size_t base = (static_cast<size_t>(row_global) * n_q_heads + h) * max_splits;
    if (tid == 0u) {
        float gmax = -3.4028234e38f;
        for (uint32_t sp = 0u; sp < lane_ns; ++sp) {
            if (part_l[base + sp] > 0.0f) {
                gmax = fmaxf(gmax, part_m[base + sp]);
            }
        }
        float gsum = 0.0f;
        for (uint32_t sp = 0u; sp < lane_ns; ++sp) {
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
    for (uint32_t sp = 0u; sp < lane_ns; ++sp) {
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
    reinterpret_cast<float4*>(out + (static_cast<size_t>(row_global) * n_q_heads + h) * 256u)[tid] = make_float4(
        acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv
    );
}

// ===========================================================================
// Wave 12.1: Native BF16 KV Cache (NO FP8 quant, NO scales, NO Q clamp!)
// Reuses `smalltide_nemochonk_dsa_mqa_attn_reduce_f32` and `_reduce_verify_batch_f32`.
// ===========================================================================

// Grid: (rows, 1, 1), Block: 256 (warps 0..3 write BF16 K+V with zero barriers; warp 4 writes FP16 ik_cache).
extern "C" __global__ void smalltide_nemochonk_dsa_kv_store_bf16_f32(
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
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

    uint32_t pos = pos0 + r;
    uint32_t phys_pos = nc_kv_phys(page_table, pos);

    if (tid < 128u) {
        float2 kf = __ldg(reinterpret_cast<const float2*>(k_in + static_cast<size_t>(r) * 256u) + tid);
        float2 vf = __ldg(reinterpret_cast<const float2*>(v_in + static_cast<size_t>(r) * 256u) + tid);
        reinterpret_cast<uint32_t*>(k_cache + static_cast<size_t>(phys_pos) * 256u)[tid] = pack_bf16x2_rne(kf.x, kf.y);
        reinterpret_cast<uint32_t*>(v_cache + static_cast<size_t>(phys_pos) * 256u)[tid] = pack_bf16x2_rne(vf.x, vf.y);
    } else if (tid < 160u && ik_cache != nullptr) {
        uint32_t lane = tid - 128u;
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
}

// Batched native BF16 DSA KV + FP16 Indexer Key store across `batch_size <= 8` lanes.
// Exact bit-for-bit match to looping `smalltide_nemochonk_dsa_kv_store_bf16_f32` per lane.
// Grid: (max_w_rows, batch_size, 1), Block: 256.
extern "C" __global__ void smalltide_nemochonk_dsa_kv_store_bf16_verify_batch_f32(
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    uint16_t* __restrict__ ik_cache,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ ik_raw,
    const float* __restrict__ k_ln_w,
    const float* __restrict__ k_ln_b,
    NcPtrBatch8 page_tables,
    NcU32Batch8 pos_starts,
    NcU32Batch8 row_starts,
    NcU32Batch8 w_rows,
    uint32_t max_w_rows,
    uint32_t batch_size,
    float ln_eps
) {
    uint32_t r = blockIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t tid = threadIdx.x;
    if (b >= batch_size || r >= max_w_rows || r >= nc_u32_batch8_get(w_rows, b) || tid >= 256u) return;
    st_pdl_wait();

    uint32_t pos = nc_u32_batch8_get(pos_starts, b) + r;
    uint32_t row_global = nc_u32_batch8_get(row_starts, b) + r;
    const uint32_t* page_table = reinterpret_cast<const uint32_t*>(nc_ptr_batch8_get(page_tables, b));
    uint32_t phys_pos = nc_kv_phys(page_table, pos);

    if (tid < 128u) {
        float2 kf = __ldg(reinterpret_cast<const float2*>(k_in + static_cast<size_t>(row_global) * 256u) + tid);
        float2 vf = __ldg(reinterpret_cast<const float2*>(v_in + static_cast<size_t>(row_global) * 256u) + tid);
        reinterpret_cast<uint32_t*>(k_cache + static_cast<size_t>(phys_pos) * 256u)[tid] = pack_bf16x2_rne(kf.x, kf.y);
        reinterpret_cast<uint32_t*>(v_cache + static_cast<size_t>(phys_pos) * 256u)[tid] = pack_bf16x2_rne(vf.x, vf.y);
    } else if (tid < 160u && ik_cache != nullptr) {
        uint32_t lane = tid - 128u;
        const float4* ik4 = reinterpret_cast<const float4*>(ik_raw + static_cast<size_t>(row_global) * 128u);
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
}

// Sparse/Dense NoPE MQA Attention with native BF16 KV cache (NO FP8 decode, NO scale multiplies,
// NO +-65504 Q clamp). Reuses `smalltide_nemochonk_dsa_mqa_attn_reduce_f32`.
// Grid: (rows, n_q_heads / 16, num_splits), Block: 128.
extern "C" __global__ void smalltide_nemochonk_dsa_mqa_attn_wmma_bf16_f32(
    float* __restrict__ out,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const float* __restrict__ q,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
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

    // Static SMEM = 43,584 B (< 48 KB): double-buffered K/V BF16 + Q in registers!
    __shared__ __align__(16) uint16_t s_kv[2][32][256 + 8];
    __shared__ uint32_t s_phys[32];
    __shared__ float s_part[4][16][32];
    __shared__ uint16_t s_p[16][32 + 8];
    __shared__ float s_rmax[16];
    __shared__ float s_rsum[16];
    __shared__ float s_alpha[16];

    uint32_t k_off_lo = t_grp << 1;
    uint32_t k_off_hi = k_off_lo + 8u;
    uint32_t sc_c0 = t_grp << 1;
    uint32_t sc_c1 = sc_c0 + 1u;
    uint32_t sc_c2 = sc_c0 + 8u;
    uint32_t sc_c3 = sc_c2 + 1u;

    uint32_t qa[4][4];
    {
        uint32_t q_row_lo = h_base + g;
        uint32_t q_row_hi = q_row_lo + 8u;
        const float* q_lo_ptr = (q_row_lo < n_q_heads) ? (q + (static_cast<size_t>(r) * n_q_heads + q_row_lo) * 256u) : nullptr;
        const float* q_hi_ptr = (q_row_hi < n_q_heads) ? (q + (static_cast<size_t>(r) * n_q_heads + q_row_hi) * 256u) : nullptr;
        auto load_bf16x2 = [&](const float* p, uint32_t col) -> uint32_t {
            if (!p) return 0u;
            float2 v = __ldg(reinterpret_cast<const float2*>(p + col));
            return pack_bf16x2_rne(v.x, v.y);
        };
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            uint32_t kl = d_base + (ks << 4) + k_off_lo;
            uint32_t kh = d_base + (ks << 4) + k_off_hi;
            qa[ks][0] = load_bf16x2(q_lo_ptr, kl);
            qa[ks][1] = load_bf16x2(q_hi_ptr, kl);
            qa[ks][2] = load_bf16x2(q_lo_ptr, kh);
            qa[ks][3] = load_bf16x2(q_hi_ptr, kh);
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

    uint32_t kv_row = tid >> 2;
    uint32_t kv_col0 = (tid & 3u) * 64u;
    uint32_t ld_mat = lane >> 3;
    uint32_t ld_row = lane & 7u;
    uint32_t ldm_k_r = (ld_mat >> 1) * 8u + ld_row;
    uint32_t ldm_k_c = (ld_mat & 1u) * 8u;
    uint32_t ldm_v_r = (ld_mat & 1u) * 8u + ld_row;
    uint32_t ldm_v_c = (ld_mat >> 1) * 8u;

    for (uint32_t kt = tile_start; kt < tile_end; ++kt) {
        uint32_t i0 = kt << 5;
        uint32_t kv_ki = i0 + kv_row;
        uint32_t phys = 0xFFFFFFFFu;
        if (kv_ki < n_keys) {
            uint32_t kv_pos = is_sparse ? topk_row[kv_ki] : kv_ki;
            phys = nc_kv_phys(page_table, kv_pos);
        }
        if ((tid & 3u) == 0u) {
            s_phys[kv_row] = phys;
        }

        // Direct 16B BF16 K copy into s_kv[0] (8 x uint4 = 64 BF16 elems = 128 B/thread).
        {
            uint4* dst4 = reinterpret_cast<uint4*>(&s_kv[0][kv_row][kv_col0]);
            if (phys == 0xFFFFFFFFu) {
                uint4 z = make_uint4(0u, 0u, 0u, 0u);
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) dst4[i] = z;
            } else {
                const uint4* ksrc4 = reinterpret_cast<const uint4*>(k_cache + static_cast<size_t>(phys) * 256u + kv_col0);
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) dst4[i] = __ldg(ksrc4 + i);
            }
        }
        __syncthreads();

        MmaTile16x16 s_tile0 = mma_zero();
        MmaTile16x16 s_tile1 = mma_zero();
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            uint32_t col = d_base + (ks << 4) + ldm_k_c;
            uint32_t b0_lo0, b1_lo0, b0_hi0, b1_hi0;
            nc_ldmatrix_x4(b0_lo0, b1_lo0, b0_hi0, b1_hi0, &s_kv[0][ldm_k_r][col]);
            st_mma_16x16x16_bf16(s_tile0, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3],
                                 b0_lo0, b1_lo0, b0_hi0, b1_hi0);

            uint32_t b0_lo1, b1_lo1, b0_hi1, b1_hi1;
            nc_ldmatrix_x4(b0_lo1, b1_lo1, b0_hi1, b1_hi1, &s_kv[0][16u + ldm_k_r][col]);
            st_mma_16x16x16_bf16(s_tile1, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3],
                                 b0_lo1, b1_lo1, b0_hi1, b1_hi1);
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

        // Direct 16B BF16 V copy into s_kv[1] (zero decode ALU, zero v_scale!).
        {
            uint4* dst4 = reinterpret_cast<uint4*>(&s_kv[1][kv_row][kv_col0]);
            if (phys == 0xFFFFFFFFu) {
                uint4 z = make_uint4(0u, 0u, 0u, 0u);
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) dst4[i] = z;
            } else {
                const uint4* vsrc4 = reinterpret_cast<const uint4*>(v_cache + static_cast<size_t>(phys) * 256u + kv_col0);
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) dst4[i] = __ldg(vsrc4 + i);
            }
        }
        __syncthreads();

        {
            uint32_t h_base_w = wid * 4u;
            bool valid_k = (s_phys[lane] != 0xFFFFFFFFu);
            #pragma unroll
            for (uint32_t hi = 0u; hi < 4u; ++hi) {
                uint32_t hq = h_base_w + hi;
                float s = -3.4028234e38f;
                if (valid_k) {
                    float raw = s_part[0][hq][lane] + s_part[1][hq][lane] + s_part[2][hq][lane] + s_part[3][hq][lane];
                    s = raw * 0.0625f;
                }
                float tile_max = nc_wave32_max(s);
                float old_max = s_rmax[hq];
                float new_max = fmaxf(old_max, tile_max);
                float alpha = (old_max > -1e37f) ? expf(old_max - new_max) : 0.0f;
                float p = (s > -1e37f) ? expf(s - new_max) : 0.0f;
                float rsum = wave32_sum(p);
                s_p[hq][lane] = f32_to_bf16_rne(p);
                if (lane == 0u) {
                    s_rmax[hq] = new_max;
                    s_rsum[hq] = fmaf(s_rsum[hq], alpha, rsum);
                    s_alpha[hq] = alpha;
                }
            }
        }
        __syncthreads();

        float al_a = s_alpha[g];
        float al_b = s_alpha[g + 8u];
        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            o_acc[nt].v[0] *= al_a; o_acc[nt].v[1] *= al_a; o_acc[nt].v[4] *= al_a; o_acc[nt].v[5] *= al_a;
            o_acc[nt].v[2] *= al_b; o_acc[nt].v[3] *= al_b; o_acc[nt].v[6] *= al_b; o_acc[nt].v[7] *= al_b;
        }
        for (uint32_t kp = 0u; kp < 32u; kp += 16u) {
            uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[g][kp + k_off_lo]);
            uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8u][kp + k_off_lo]);
            uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[g][kp + k_off_hi]);
            uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8u][kp + k_off_hi]);
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                uint32_t col_base = d_base + (nt << 4);
                uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
                nc_ldmatrix_x4_trans(b0_lo, b1_lo, b0_hi, b1_hi, &s_kv[1][kp + ldm_v_r][col_base + ldm_v_c]);
                st_mma_16x16x16_bf16(o_acc[nt], pa0, pa1, pa2, pa3, b0_lo, b1_lo, b0_hi, b1_hi);
            }
        }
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

// Wave 17B: Prefill Sparse/Dense NoPE MQA Attention with native BF16 KV cache (32 Q heads/CTA!).
// Fixes both bottlenecks of `smalltide_nemochonk_dsa_mqa_attn_wmma_bf16_f32`:
//   1. Loads K, V, page_table, and topk_indices ONCE for all 32 Q heads (2x less DRAM!).
//   2. True 2-stage 4-buffer `cp.async.cg.shared.global.16` double-buffering (s_k[2] + s_v[2])
//      with 100% coalesced warp-per-token (512B/warp) loads and XOR-swizzled bank-conflict-free SMEM!
//   3. Zero dynamic SMEM opt-in: 32,768 + 8,704 + 1,024 + 512 = 43,008 B (42.0 KiB < 48 KiB!).
// Grid: (rows, n_q_heads / 32, 1), Block: 256 (8 warps = 2 head-groups x 4 D-slices).
extern "C" __global__ __launch_bounds__(256, 2) void smalltide_nemochonk_dsa_mqa_attn_wmma_bf16_h32_prefill_f32(
    float* __restrict__ out,
    const float* __restrict__ q,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const uint32_t* __restrict__ page_table,
    const uint32_t* __restrict__ topk_indices,
    uint32_t n_q_heads,
    uint32_t pos0,
    uint32_t rows,
    uint32_t topk
) {
    st_pdl_wait();
    const uint32_t r = blockIdx.x;
    const uint32_t h_cta_base = blockIdx.y * 32u;
    if (r >= rows || h_cta_base >= n_q_heads) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2u;
    const uint32_t t_grp = lane & 3u;
    const uint32_t hw = wid >> 2u;     // 0: heads +0..15, 1: heads +16..31
    const uint32_t dw = wid & 3u;      // 0..3: D-slice dw * 64..+64
    const uint32_t h_base = h_cta_base + hw * 16u;
    const uint32_t d_base = dw * 64u;

    const uint32_t pos = pos0 + r;
    const bool is_sparse = (topk_indices != nullptr) && (pos + 1u > topk);
    const uint32_t n_keys = is_sparse ? topk : (pos + 1u);
    const uint32_t n_tiles = (n_keys + 15u) >> 4u;
    if (n_tiles == 0u) return;

    // Static SMEM = 43,008 B (42.0 KiB < 48 KiB, zero opt-in!):
    //   s_k[2][16][256] + s_v[2][16][256] (XOR-swizzled 16B chunks, zero padding)
    __shared__ __align__(16) uint16_t s_k[2][16][256];
    __shared__ __align__(16) uint16_t s_v[2][16][256];
    __shared__ float s_part[2][4][16][17]; // padded stride 17 for conflict-free writes & reads
    __shared__ uint16_t s_p[32][16];
    __shared__ uint32_t s_phys[2][16];
    __shared__ float s_rmax[32];
    __shared__ float s_rsum[32];
    __shared__ float s_alpha[32];

    const uint32_t k_off_lo = t_grp << 1u;
    const uint32_t k_off_hi = k_off_lo + 8u;
    const uint32_t sc_c0 = t_grp << 1u;
    const uint32_t sc_c1 = sc_c0 + 1u;
    const uint32_t sc_c2 = sc_c0 + 8u;
    const uint32_t sc_c3 = sc_c2 + 1u;

    // Hoist Q[r, h_base..+16, d_base..+64] into 16 BF16x2 registers.
    uint32_t qa[4][4];
    {
        const uint32_t q_row_lo = h_base + g;
        const uint32_t q_row_hi = q_row_lo + 8u;
        const float* q_lo_ptr = (q_row_lo < n_q_heads) ? (q + (static_cast<size_t>(r) * n_q_heads + q_row_lo) * 256u) : nullptr;
        const float* q_hi_ptr = (q_row_hi < n_q_heads) ? (q + (static_cast<size_t>(r) * n_q_heads + q_row_hi) * 256u) : nullptr;
        auto load_bf16x2 = [&](const float* p, uint32_t col) -> uint32_t {
            if (!p) return 0u;
            float2 v = __ldg(reinterpret_cast<const float2*>(p + col));
            return pack_bf16x2_rne(v.x, v.y);
        };
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t kl = d_base + (ks << 4u) + k_off_lo;
            const uint32_t kh = d_base + (ks << 4u) + k_off_hi;
            qa[ks][0] = load_bf16x2(q_lo_ptr, kl);
            qa[ks][1] = load_bf16x2(q_hi_ptr, kl);
            qa[ks][2] = load_bf16x2(q_lo_ptr, kh);
            qa[ks][3] = load_bf16x2(q_hi_ptr, kh);
        }
    }
    if (tid < 32u) {
        s_rmax[tid] = -3.4028234e38f;
        s_rsum[tid] = 0.0f;
    }

    MmaTile16x16 o_acc[4];
    #pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) o_acc[nt] = mma_zero();

    const uint32_t* topk_row = is_sparse ? (topk_indices + static_cast<size_t>(r) * topk) : nullptr;
    const uint4* k_u4 = reinterpret_cast<const uint4*>(k_cache);
    const uint4* v_u4 = reinterpret_cast<const uint4*>(v_cache);

    const uint32_t ld_mat = lane >> 3u;
    const uint32_t ld_row = lane & 7u;
    const uint32_t ldm_k_r = (ld_mat >> 1u) * 8u + ld_row;
    const uint32_t ldm_k_c16 = ld_mat & 1u;
    const uint32_t ldm_v_r = (ld_mat & 1u) * 8u + ld_row;
    const uint32_t ldm_v_c16 = ld_mat >> 1u;

    // Warp-coalesced 512B/token async copy: 8 warps copy 16 rows in 2 iterations (row = wid + iter * 8).
    auto issue_kv_tile = [&](uint32_t tile, uint32_t buf, bool load_k, bool load_v) {
        const uint32_t i0 = tile << 4u;
        uint32_t phys_arr[2];
        #pragma unroll
        for (uint32_t it = 0u; it < 2u; ++it) {
            const uint32_t row = wid + it * 8u;
            const uint32_t kv_ki = i0 + row;
            uint32_t phys = 0xFFFFFFFFu;
            if (load_k) {
                if (kv_ki < n_keys) {
                    const uint32_t kv_pos = is_sparse ? __ldg(topk_row + kv_ki) : kv_ki;
                    phys = nc_kv_phys(page_table, kv_pos);
                }
                if (lane == 0u) s_phys[buf][row] = phys;
            } else {
                phys = s_phys[buf][row];
            }
            phys_arr[it] = phys;
        }
        if (load_k) {
            #pragma unroll
            for (uint32_t it = 0u; it < 2u; ++it) {
                const uint32_t row = wid + it * 8u;
                const uint32_t phys = phys_arr[it];
                uint4* dst = reinterpret_cast<uint4*>(s_k[buf][row]) + (lane ^ (row & 7u));
                if (phys != 0xFFFFFFFFu) {
                    st_cp_async16(dst, k_u4 + static_cast<size_t>(phys) * 32u + lane);
                } else {
                    *dst = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            st_cp_async_commit();
        }
        if (load_v) {
            #pragma unroll
            for (uint32_t it = 0u; it < 2u; ++it) {
                const uint32_t row = wid + it * 8u;
                const uint32_t phys = phys_arr[it];
                uint4* dst = reinterpret_cast<uint4*>(s_v[buf][row]) + (lane ^ (row & 7u));
                if (phys != 0xFFFFFFFFu) {
                    st_cp_async16(dst, v_u4 + static_cast<size_t>(phys) * 32u + lane);
                } else {
                    *dst = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            st_cp_async_commit();
        }
    };

    // Prologue: prefetch tile 0 (K[0] = group 1, V[0] = group 2).
    issue_kv_tile(0u, 0u, true, true);

    for (uint32_t kt = 0u; kt < n_tiles; ++kt) {
        const uint32_t buf = kt & 1u;
        const uint32_t nbuf = buf ^ 1u;

        // Wait for K[kt] (V[kt] stays in flight behind Q@K^T!).
        st_cp_async_wait(1u);
        __syncthreads();

        // Q @ K[kt]^T for warp's 64 head dims x 16 keys (4 MMAs).
        MmaTile16x16 s_tile = mma_zero();
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t col_c16 = (dw * 8u + ks * 2u + ldm_k_c16) ^ (ldm_k_r & 7u);
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            nc_ldmatrix_x4(b0_lo, b1_lo, b0_hi, b1_hi, &s_k[buf][ldm_k_r][col_c16 << 3u]);
            st_mma_16x16x16_bf16(s_tile, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3],
                                 b0_lo, b1_lo, b0_hi, b1_hi);
        }
        s_part[hw][dw][g][sc_c0] = s_tile.v[0];
        s_part[hw][dw][g][sc_c1] = s_tile.v[1];
        s_part[hw][dw][g][sc_c2] = s_tile.v[4];
        s_part[hw][dw][g][sc_c3] = s_tile.v[5];
        s_part[hw][dw][g + 8u][sc_c0] = s_tile.v[2];
        s_part[hw][dw][g + 8u][sc_c1] = s_tile.v[3];
        s_part[hw][dw][g + 8u][sc_c2] = s_tile.v[6];
        s_part[hw][dw][g + 8u][sc_c3] = s_tile.v[7];

        // Wait for V[kt] AND ensure s_part visible + all warps finished reading K[kt].
        st_cp_async_wait(0u);
        __syncthreads();

        // Issue K[kt+1] & V[kt+1] async copies into nbuf (overlaps softmax + P@V[kt]!).
        if (kt + 1u < n_tiles) {
            issue_kv_tile(kt + 1u, nbuf, true, true);
        }

        // Parallel online softmax over 16 keys for all 32 Q heads (8 warps x 4 heads/warp,
        // 2 heads in parallel using 16-lane sub-warps -> only 2 iterations/warp!).
        {
            const uint32_t k_sub = lane & 15u;
            const uint32_t h_pair = lane >> 4u; // 0 or 1
            const bool valid_k = (s_phys[buf][k_sub] != 0xFFFFFFFFu);
            #pragma unroll
            for (uint32_t hp = 0u; hp < 2u; ++hp) {
                const uint32_t hq = wid * 4u + hp * 2u + h_pair;
                const uint32_t hwl = hq >> 4u;
                const uint32_t hql = hq & 15u;
                float s = -3.4028234e38f;
                if (valid_k) {
                    const float raw = s_part[hwl][0][hql][k_sub]
                                    + s_part[hwl][1][hql][k_sub]
                                    + s_part[hwl][2][hql][k_sub]
                                    + s_part[hwl][3][hql][k_sub];
                    s = raw * 0.0625f;
                }
                float tile_max = s;
                #pragma unroll
                for (int off = 8; off >= 1; off >>= 1) {
                    tile_max = fmaxf(tile_max, __shfl_xor_sync(0xFFFFFFFFu, tile_max, off));
                }
                const float old_max = s_rmax[hq];
                const float new_max = fmaxf(old_max, tile_max);
                const float alpha = (old_max > -1e37f) ? __expf(old_max - new_max) : 0.0f;
                const float p = (s > -1e37f) ? __expf(s - new_max) : 0.0f;
                float rsum = p;
                #pragma unroll
                for (int off = 8; off >= 1; off >>= 1) {
                    rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, off);
                }
                s_p[hq][k_sub] = f32_to_bf16_rne(p);
                if (k_sub == 0u) {
                    s_rmax[hq] = new_max;
                    s_rsum[hq] = fmaf(s_rsum[hq], alpha, rsum);
                    s_alpha[hq] = alpha;
                }
            }
        }
        __syncthreads();

        // Rescale O and compute P @ V[kt] (1 x 16-key step, 4 MMAs).
        const float al_a = s_alpha[hw * 16u + g];
        const float al_b = s_alpha[hw * 16u + g + 8u];
        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            o_acc[nt].v[0] *= al_a; o_acc[nt].v[1] *= al_a; o_acc[nt].v[4] *= al_a; o_acc[nt].v[5] *= al_a;
            o_acc[nt].v[2] *= al_b; o_acc[nt].v[3] *= al_b; o_acc[nt].v[6] *= al_b; o_acc[nt].v[7] *= al_b;
        }
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[hw * 16u + g][k_off_lo]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_p[hw * 16u + g + 8u][k_off_lo]);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[hw * 16u + g][k_off_hi]);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_p[hw * 16u + g + 8u][k_off_hi]);
        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            const uint32_t col_c16 = (dw * 8u + nt * 2u + ldm_v_c16) ^ (ldm_v_r & 7u);
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            nc_ldmatrix_x4_trans(b0_lo, b1_lo, b0_hi, b1_hi, &s_v[buf][ldm_v_r][col_c16 << 3u]);
            st_mma_16x16x16_bf16(o_acc[nt], pa0, pa1, pa2, pa3, b0_lo, b1_lo, b0_hi, b1_hi);
        }
    }

    const float inv_a = (s_rsum[hw * 16u + g] > 0.0f) ? (1.0f / s_rsum[hw * 16u + g]) : 0.0f;
    const float inv_b = (s_rsum[hw * 16u + g + 8u] > 0.0f) ? (1.0f / s_rsum[hw * 16u + g + 8u]) : 0.0f;
    if ((h_base + g) < n_q_heads) {
        float* dst_a = out + (static_cast<size_t>(r) * n_q_heads + (h_base + g)) * 256u + d_base;
        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            const uint32_t off = nt << 4u;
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
            const uint32_t off = nt << 4u;
            dst_b[off + sc_c0] = o_acc[nt].v[2] * inv_b;
            dst_b[off + sc_c1] = o_acc[nt].v[3] * inv_b;
            dst_b[off + sc_c2] = o_acc[nt].v[6] * inv_b;
            dst_b[off + sc_c3] = o_acc[nt].v[7] * inv_b;
        }
    }
}

// Wave 17B-Fix (1): Dense causal BF16 prefill for `n_q_heads == 16`.
// Pairs 2 adjacent query rows (r_a, r_b) x 16 heads = 32 Q-rows sharing K, V, and page_table loads (2x less DRAM!).
// Uses 4-buffer warp-coalesced 512B/token `cp.async.cg.shared.global.16` double-buffering (s_k[2] + s_v[2]),
// XOR-swizzled bank-conflict-free SMEM, exact 1-token causal masking between r_a and r_b, 44,032 B static SMEM.
// Grid: (ceil(rows / 2), 1, 1), Block: 256 (8 warps = 2 rows x 4 D-slices).
extern "C" __global__ __launch_bounds__(256, 2) void smalltide_nemochonk_dsa_mqa_attn_wmma_bf16_h16_dense_pair_f32(
    float* __restrict__ out,
    const float* __restrict__ q,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const uint32_t* __restrict__ page_table,
    uint32_t pos0,
    uint32_t rows
) {
    st_pdl_wait();
    const uint32_t r_a = blockIdx.x * 2u;
    if (r_a >= rows) return;
    const uint32_t r_b = r_a + 1u;
    const bool has_b = (r_b < rows);

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2u;
    const uint32_t t_grp = lane & 3u;
    const uint32_t hw = wid >> 2u;     // 0: row r_a, 1: row r_b
    const uint32_t dw = wid & 3u;      // 0..3: D-slice dw * 64..+64
    const uint32_t d_base = dw * 64u;
    const uint32_t my_r = (hw == 0u) ? r_a : r_b;
    const bool my_valid = (hw == 0u) || has_b;

    const uint32_t pos_a = pos0 + r_a;
    const uint32_t pos_b = has_b ? (pos0 + r_b) : pos_a;
    const uint32_t n_keys = pos_b + 1u;
    const uint32_t n_tiles = (n_keys + 15u) >> 4u;
    if (n_tiles == 0u) return;

    __shared__ __align__(16) uint16_t s_k[2][16][256];
    __shared__ __align__(16) uint16_t s_v[2][16][256];
    __shared__ float s_part[2][4][16][17];
    __shared__ uint16_t s_p[32][16];
    __shared__ uint32_t s_phys[2][16];
    __shared__ float s_rmax[32];
    __shared__ float s_rsum[32];
    __shared__ float s_alpha[32];

    const uint32_t k_off_lo = t_grp << 1u;
    const uint32_t k_off_hi = k_off_lo + 8u;
    const uint32_t sc_c0 = t_grp << 1u;
    const uint32_t sc_c1 = sc_c0 + 1u;
    const uint32_t sc_c2 = sc_c0 + 8u;
    const uint32_t sc_c3 = sc_c2 + 1u;

    uint32_t qa[4][4];
    {
        const uint32_t q_row_lo = g;
        const uint32_t q_row_hi = g + 8u;
        const float* q_lo_ptr = my_valid ? (q + (static_cast<size_t>(my_r) * 16u + q_row_lo) * 256u) : nullptr;
        const float* q_hi_ptr = my_valid ? (q + (static_cast<size_t>(my_r) * 16u + q_row_hi) * 256u) : nullptr;
        auto load_bf16x2 = [&](const float* p, uint32_t col) -> uint32_t {
            if (!p) return 0u;
            float2 v = __ldg(reinterpret_cast<const float2*>(p + col));
            return pack_bf16x2_rne(v.x, v.y);
        };
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t kl = d_base + (ks << 4u) + k_off_lo;
            const uint32_t kh = d_base + (ks << 4u) + k_off_hi;
            qa[ks][0] = load_bf16x2(q_lo_ptr, kl);
            qa[ks][1] = load_bf16x2(q_hi_ptr, kl);
            qa[ks][2] = load_bf16x2(q_lo_ptr, kh);
            qa[ks][3] = load_bf16x2(q_hi_ptr, kh);
        }
    }
    if (tid < 32u) {
        s_rmax[tid] = -3.4028234e38f;
        s_rsum[tid] = 0.0f;
    }

    MmaTile16x16 o_acc[4];
    #pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) o_acc[nt] = mma_zero();

    const uint4* k_u4 = reinterpret_cast<const uint4*>(k_cache);
    const uint4* v_u4 = reinterpret_cast<const uint4*>(v_cache);

    const uint32_t ld_mat = lane >> 3u;
    const uint32_t ld_row = lane & 7u;
    const uint32_t ldm_k_r = (ld_mat >> 1u) * 8u + ld_row;
    const uint32_t ldm_k_c16 = ld_mat & 1u;
    const uint32_t ldm_v_r = (ld_mat & 1u) * 8u + ld_row;
    const uint32_t ldm_v_c16 = ld_mat >> 1u;

    auto issue_kv_tile = [&](uint32_t tile, uint32_t buf) {
        const uint32_t i0 = tile << 4u;
        uint32_t phys_arr[2];
        #pragma unroll
        for (uint32_t it = 0u; it < 2u; ++it) {
            const uint32_t row = wid + it * 8u;
            const uint32_t kv_pos = i0 + row;
            uint32_t phys = 0xFFFFFFFFu;
            if (kv_pos < n_keys) {
                phys = nc_kv_phys(page_table, kv_pos);
            }
            if (lane == 0u) s_phys[buf][row] = phys;
            phys_arr[it] = phys;
        }
        #pragma unroll
        for (uint32_t it = 0u; it < 2u; ++it) {
            const uint32_t row = wid + it * 8u;
            const uint32_t phys = phys_arr[it];
            uint4* dst = reinterpret_cast<uint4*>(s_k[buf][row]) + (lane ^ (row & 7u));
            if (phys != 0xFFFFFFFFu) {
                st_cp_async16(dst, k_u4 + static_cast<size_t>(phys) * 32u + lane);
            } else {
                *dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        st_cp_async_commit();
        #pragma unroll
        for (uint32_t it = 0u; it < 2u; ++it) {
            const uint32_t row = wid + it * 8u;
            const uint32_t phys = phys_arr[it];
            uint4* dst = reinterpret_cast<uint4*>(s_v[buf][row]) + (lane ^ (row & 7u));
            if (phys != 0xFFFFFFFFu) {
                st_cp_async16(dst, v_u4 + static_cast<size_t>(phys) * 32u + lane);
            } else {
                *dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        st_cp_async_commit();
    };

    issue_kv_tile(0u, 0u);

    for (uint32_t kt = 0u; kt < n_tiles; ++kt) {
        const uint32_t buf = kt & 1u;
        const uint32_t nbuf = buf ^ 1u;
        const uint32_t i0 = kt << 4u;

        st_cp_async_wait(1u);
        __syncthreads();

        MmaTile16x16 s_tile = mma_zero();
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t col_c16 = (dw * 8u + ks * 2u + ldm_k_c16) ^ (ldm_k_r & 7u);
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            nc_ldmatrix_x4(b0_lo, b1_lo, b0_hi, b1_hi, &s_k[buf][ldm_k_r][col_c16 << 3u]);
            st_mma_16x16x16_bf16(s_tile, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3],
                                 b0_lo, b1_lo, b0_hi, b1_hi);
        }
        s_part[hw][dw][g][sc_c0] = s_tile.v[0];
        s_part[hw][dw][g][sc_c1] = s_tile.v[1];
        s_part[hw][dw][g][sc_c2] = s_tile.v[4];
        s_part[hw][dw][g][sc_c3] = s_tile.v[5];
        s_part[hw][dw][g + 8u][sc_c0] = s_tile.v[2];
        s_part[hw][dw][g + 8u][sc_c1] = s_tile.v[3];
        s_part[hw][dw][g + 8u][sc_c2] = s_tile.v[6];
        s_part[hw][dw][g + 8u][sc_c3] = s_tile.v[7];

        st_cp_async_wait(0u);
        __syncthreads();

        if (kt + 1u < n_tiles) {
            issue_kv_tile(kt + 1u, nbuf);
        }

        // Exact 1-token causal masking: hwl=0 -> pos_a, hwl=1 -> pos_b.
        {
            const uint32_t k_sub = lane & 15u;
            const uint32_t h_pair = lane >> 4u;
            const uint32_t k_pos = i0 + k_sub;
            const bool phys_ok = (s_phys[buf][k_sub] != 0xFFFFFFFFu);
            #pragma unroll
            for (uint32_t hp = 0u; hp < 2u; ++hp) {
                const uint32_t hq = wid * 4u + hp * 2u + h_pair;
                const uint32_t hwl = hq >> 4u;
                const uint32_t hql = hq & 15u;
                const uint32_t row_pos_hw = (hwl == 0u) ? pos_a : pos_b;
                const bool valid_k = phys_ok && (k_pos <= row_pos_hw);
                float s = -3.4028234e38f;
                if (valid_k) {
                    const float raw = s_part[hwl][0][hql][k_sub]
                                    + s_part[hwl][1][hql][k_sub]
                                    + s_part[hwl][2][hql][k_sub]
                                    + s_part[hwl][3][hql][k_sub];
                    s = raw * 0.0625f;
                }
                float tile_max = s;
                #pragma unroll
                for (int off = 8; off >= 1; off >>= 1) {
                    tile_max = fmaxf(tile_max, __shfl_xor_sync(0xFFFFFFFFu, tile_max, off));
                }
                const float old_max = s_rmax[hq];
                const float new_max = fmaxf(old_max, tile_max);
                const float alpha = (old_max > -1e37f) ? __expf(old_max - new_max) : 0.0f;
                const float p = (s > -1e37f) ? __expf(s - new_max) : 0.0f;
                float rsum = p;
                #pragma unroll
                for (int off = 8; off >= 1; off >>= 1) {
                    rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, off);
                }
                s_p[hq][k_sub] = f32_to_bf16_rne(p);
                if (k_sub == 0u) {
                    s_rmax[hq] = new_max;
                    s_rsum[hq] = fmaf(s_rsum[hq], alpha, rsum);
                    s_alpha[hq] = alpha;
                }
            }
        }
        __syncthreads();

        const float al_a = s_alpha[hw * 16u + g];
        const float al_b = s_alpha[hw * 16u + g + 8u];
        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            o_acc[nt].v[0] *= al_a; o_acc[nt].v[1] *= al_a; o_acc[nt].v[4] *= al_a; o_acc[nt].v[5] *= al_a;
            o_acc[nt].v[2] *= al_b; o_acc[nt].v[3] *= al_b; o_acc[nt].v[6] *= al_b; o_acc[nt].v[7] *= al_b;
        }
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[hw * 16u + g][k_off_lo]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_p[hw * 16u + g + 8u][k_off_lo]);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[hw * 16u + g][k_off_hi]);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_p[hw * 16u + g + 8u][k_off_hi]);
        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            const uint32_t col_c16 = (dw * 8u + nt * 2u + ldm_v_c16) ^ (ldm_v_r & 7u);
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            nc_ldmatrix_x4_trans(b0_lo, b1_lo, b0_hi, b1_hi, &s_v[buf][ldm_v_r][col_c16 << 3u]);
            st_mma_16x16x16_bf16(o_acc[nt], pa0, pa1, pa2, pa3, b0_lo, b1_lo, b0_hi, b1_hi);
        }
    }

    if (!my_valid) return;
    const float inv_a = (s_rsum[hw * 16u + g] > 0.0f) ? (1.0f / s_rsum[hw * 16u + g]) : 0.0f;
    const float inv_b = (s_rsum[hw * 16u + g + 8u] > 0.0f) ? (1.0f / s_rsum[hw * 16u + g + 8u]) : 0.0f;
    float* dst_a = out + (static_cast<size_t>(my_r) * 16u + g) * 256u + d_base;
    float* dst_b = out + (static_cast<size_t>(my_r) * 16u + g + 8u) * 256u + d_base;
    #pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
        const uint32_t off = nt << 4u;
        dst_a[off + sc_c0] = o_acc[nt].v[0] * inv_a;
        dst_a[off + sc_c1] = o_acc[nt].v[1] * inv_a;
        dst_a[off + sc_c2] = o_acc[nt].v[4] * inv_a;
        dst_a[off + sc_c3] = o_acc[nt].v[5] * inv_a;
        dst_b[off + sc_c0] = o_acc[nt].v[2] * inv_b;
        dst_b[off + sc_c1] = o_acc[nt].v[3] * inv_b;
        dst_b[off + sc_c2] = o_acc[nt].v[6] * inv_b;
        dst_b[off + sc_c3] = o_acc[nt].v[7] * inv_b;
    }
}

// Wave 20B (B1): Dense causal FP8-KV prefill for `n_q_heads == 16`.
// Pairs 2 adjacent query rows (r_a, r_b) x 16 heads = 32 Q-rows sharing FP8 K, V, k_scales, v_scales,
// and page_table loads (2x less DRAM than 1-row-per-CTA!).
// Double-buffered XOR-swizzled FP16 SMEM (43,136 B < 48 KiB, zero opt-in, 2 CTAs/SM),
// 2 barriers/tile, raw FP8 `uint4` prefetch overlapped with Q@K^T MMA and decoded via `cvt.rn.f16x2.e4m3x2`.
// Grid: (ceil(rows / 2), 1, 1), Block: 256 (8 warps = 2 rows x 4 D-slices).
extern "C" __global__ __launch_bounds__(256, 2) void smalltide_nemochonk_dsa_mqa_attn_wmma_fp8_h16_dense_pair_f32(
    float* __restrict__ out,
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_cache,
    const float* __restrict__ v_scales,
    const uint32_t* __restrict__ page_table,
    uint32_t pos0,
    uint32_t rows
) {
    st_pdl_wait();
    const uint32_t r_a = blockIdx.x * 2u;
    if (r_a >= rows) return;
    const uint32_t r_b = r_a + 1u;
    const bool has_b = (r_b < rows);

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2u;
    const uint32_t t_grp = lane & 3u;
    const uint32_t hw = wid >> 2u;     // 0: row r_a, 1: row r_b
    const uint32_t dw = wid & 3u;      // 0..3: D-slice dw * 64..+64
    const uint32_t d_base = dw * 64u;
    const uint32_t my_r = (hw == 0u) ? r_a : r_b;
    const bool my_valid = (hw == 0u) || has_b;

    const uint32_t pos_a = pos0 + r_a;
    const uint32_t pos_b = has_b ? (pos0 + r_b) : pos_a;
    const uint32_t n_keys = pos_b + 1u;
    const uint32_t n_tiles = (n_keys + 15u) >> 4u;
    if (n_tiles == 0u) return;

    __shared__ __align__(16) uint16_t s_k[2][16][256];
    __shared__ __align__(16) uint16_t s_v[2][16][256];
    __shared__ float s_part[2][4][16][17];
    __shared__ uint16_t s_p[32][16];
    __shared__ uint32_t s_phys[2][16];
    __shared__ float s_ksc[2][16];
    __shared__ float s_rmax[32];
    __shared__ float s_rsum[32];
    __shared__ float s_alpha[32];

    const uint32_t k_off_lo = t_grp << 1u;
    const uint32_t k_off_hi = k_off_lo + 8u;
    const uint32_t sc_c0 = t_grp << 1u;
    const uint32_t sc_c1 = sc_c0 + 1u;
    const uint32_t sc_c2 = sc_c0 + 8u;
    const uint32_t sc_c3 = sc_c2 + 1u;

    uint32_t qa[4][4];
    {
        const float* q_lo_ptr = my_valid ? (q + (static_cast<size_t>(my_r) * 16u + g) * 256u) : nullptr;
        const float* q_hi_ptr = my_valid ? (q + (static_cast<size_t>(my_r) * 16u + g + 8u) * 256u) : nullptr;
        auto load_f16x2 = [&](const float* p, uint32_t col) -> uint32_t {
            if (!p) return 0u;
            float2 v = __ldg(reinterpret_cast<const float2*>(p + col));
            return pack_f16x2_rn(fminf(fmaxf(v.x, -65504.0f), 65504.0f), fminf(fmaxf(v.y, -65504.0f), 65504.0f));
        };
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t kl = d_base + (ks << 4u) + k_off_lo;
            const uint32_t kh = d_base + (ks << 4u) + k_off_hi;
            qa[ks][0] = load_f16x2(q_lo_ptr, kl);
            qa[ks][1] = load_f16x2(q_hi_ptr, kl);
            qa[ks][2] = load_f16x2(q_lo_ptr, kh);
            qa[ks][3] = load_f16x2(q_hi_ptr, kh);
        }
    }
    if (tid < 32u) {
        s_rmax[tid] = -3.4028234e38f;
        s_rsum[tid] = 0.0f;
    }

    MmaTile16x16 o_acc[4];
    #pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) o_acc[nt] = mma_zero();

    // 256 threads = 16 tokens x 16 uint4s/token (16 B FP8 * 16 = 256 B/token exact!).
    const uint32_t ld_kv_row = tid >> 4u;
    const uint32_t ld_kv_c16 = tid & 15u;
    const uint32_t swz_lo = (ld_kv_c16 * 2u + 0u) ^ (ld_kv_row & 7u);
    const uint32_t swz_hi = (ld_kv_c16 * 2u + 1u) ^ (ld_kv_row & 7u);
    const uint4* k_u4 = reinterpret_cast<const uint4*>(k_cache);
    const uint4* v_u4 = reinterpret_cast<const uint4*>(v_cache);

    const uint32_t ld_mat = lane >> 3u;
    const uint32_t ld_row = lane & 7u;
    const uint32_t ldm_k_r = (ld_mat >> 1u) * 8u + ld_row;
    const uint32_t ldm_k_c16 = ld_mat & 1u;
    const uint32_t ldm_v_r = (ld_mat & 1u) * 8u + ld_row;
    const uint32_t ldm_v_c16 = ld_mat >> 1u;

    auto prefetch_tile = [&](uint32_t tile, uint32_t& phys_o, float& ksc_o, float& vsc_o, uint4& k_o, uint4& v_o) {
        const uint32_t kv_pos = (tile << 4u) + ld_kv_row;
        phys_o = 0xFFFFFFFFu;
        ksc_o = 0.0f;
        vsc_o = 0.0f;
        k_o = make_uint4(0u, 0u, 0u, 0u);
        v_o = make_uint4(0u, 0u, 0u, 0u);
        if (kv_pos < n_keys) {
            phys_o = nc_kv_phys(page_table, kv_pos);
            ksc_o = __ldg(k_scales + phys_o);
            vsc_o = __ldg(v_scales + phys_o);
            size_t base4 = static_cast<size_t>(phys_o) * 16u + ld_kv_c16;
            k_o = __ldg(k_u4 + base4);
            v_o = __ldg(v_u4 + base4);
        }
    };

    auto store_tile = [&](uint32_t buf, uint32_t phys_i, float ksc_i, float vsc_i, uint4 kw, uint4 vw) {
        if (ld_kv_c16 == 0u) {
            s_phys[buf][ld_kv_row] = phys_i;
            s_ksc[buf][ld_kv_row] = ksc_i;
        }
        uint4* kd = reinterpret_cast<uint4*>(s_k[buf][ld_kv_row]);
        uint4* vd = reinterpret_cast<uint4*>(s_v[buf][ld_kv_row]);
        if (phys_i == 0xFFFFFFFFu) {
            uint4 z = make_uint4(0u, 0u, 0u, 0u);
            kd[swz_lo] = z;
            kd[swz_hi] = z;
            vd[swz_lo] = z;
            vd[swz_hi] = z;
        } else {
            kd[swz_lo] = make_uint4(
                decode_fp8x2_half2_bits(static_cast<uint16_t>(kw.x & 0xFFFFu)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(kw.x >> 16)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(kw.y & 0xFFFFu)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(kw.y >> 16))
            );
            kd[swz_hi] = make_uint4(
                decode_fp8x2_half2_bits(static_cast<uint16_t>(kw.z & 0xFFFFu)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(kw.z >> 16)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(kw.w & 0xFFFFu)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(kw.w >> 16))
            );
            half2 hvsc = __float2half2_rn(vsc_i);
            auto dec_v2 = [&](uint32_t pair) -> uint32_t {
                half2 h = __hmul2(decode_fp8x2_half2(static_cast<uint16_t>(pair)), hvsc);
                return *reinterpret_cast<const uint32_t*>(&h);
            };
            vd[swz_lo] = make_uint4(dec_v2(vw.x & 0xFFFFu), dec_v2(vw.x >> 16), dec_v2(vw.y & 0xFFFFu), dec_v2(vw.y >> 16));
            vd[swz_hi] = make_uint4(dec_v2(vw.z & 0xFFFFu), dec_v2(vw.z >> 16), dec_v2(vw.w & 0xFFFFu), dec_v2(vw.w >> 16));
        }
    };

    // Prologue: load + decode tile 0 into buffer 0.
    {
        uint32_t p0;
        float ks0, vs0;
        uint4 k0, v0;
        prefetch_tile(0u, p0, ks0, vs0, k0, v0);
        store_tile(0u, p0, ks0, vs0, k0, v0);
    }
    __syncthreads();

    for (uint32_t kt = 0u; kt < n_tiles; ++kt) {
        const uint32_t buf = kt & 1u;
        const uint32_t nbuf = buf ^ 1u;
        const uint32_t i0 = kt << 4u;

        // Prefetch tile kt+1 raw FP8 into registers overlapping Q @ K[buf]^T MMA!
        uint32_t pn = 0xFFFFFFFFu;
        float ksn = 0.0f, vsn = 0.0f;
        uint4 kn = make_uint4(0u, 0u, 0u, 0u), vn = make_uint4(0u, 0u, 0u, 0u);
        if (kt + 1u < n_tiles) {
            prefetch_tile(kt + 1u, pn, ksn, vsn, kn, vn);
        }

        MmaTile16x16 s_tile = mma_zero();
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t col_c16 = (dw * 8u + ks * 2u + ldm_k_c16) ^ (ldm_k_r & 7u);
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            nc_ldmatrix_x4(b0_lo, b1_lo, b0_hi, b1_hi, &s_k[buf][ldm_k_r][col_c16 << 3u]);
            st_mma_16x16x16_f16(s_tile, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3],
                                b0_lo, b1_lo, b0_hi, b1_hi);
        }
        s_part[hw][dw][g][sc_c0] = s_tile.v[0];
        s_part[hw][dw][g][sc_c1] = s_tile.v[1];
        s_part[hw][dw][g][sc_c2] = s_tile.v[4];
        s_part[hw][dw][g][sc_c3] = s_tile.v[5];
        s_part[hw][dw][g + 8u][sc_c0] = s_tile.v[2];
        s_part[hw][dw][g + 8u][sc_c1] = s_tile.v[3];
        s_part[hw][dw][g + 8u][sc_c2] = s_tile.v[6];
        s_part[hw][dw][g + 8u][sc_c3] = s_tile.v[7];

        // Barrier 1/2: s_part ready; prior P@V finished reading s_v[nbuf] & s_p & s_alpha!
        __syncthreads();

        // Decode prefetched tile kt+1 into s_k[nbuf], s_v[nbuf], s_phys[nbuf], s_ksc[nbuf]!
        if (kt + 1u < n_tiles) {
            store_tile(nbuf, pn, ksn, vsn, kn, vn);
        }

        // Exact 1-token causal masking: hwl=0 -> pos_a, hwl=1 -> pos_b.
        {
            const uint32_t k_sub = lane & 15u;
            const uint32_t h_pair = lane >> 4u;
            const uint32_t k_pos = i0 + k_sub;
            const bool phys_ok = (s_phys[buf][k_sub] != 0xFFFFFFFFu);
            const float ksc_lane = phys_ok ? (s_ksc[buf][k_sub] * 0.0625f) : 0.0f;
            #pragma unroll
            for (uint32_t hp = 0u; hp < 2u; ++hp) {
                const uint32_t hq = wid * 4u + hp * 2u + h_pair;
                const uint32_t hwl = hq >> 4u;
                const uint32_t hql = hq & 15u;
                const uint32_t row_pos_hw = (hwl == 0u) ? pos_a : pos_b;
                const bool valid_k = phys_ok && (k_pos <= row_pos_hw);
                float s = -3.4028234e38f;
                if (valid_k) {
                    const float raw = s_part[hwl][0][hql][k_sub]
                                    + s_part[hwl][1][hql][k_sub]
                                    + s_part[hwl][2][hql][k_sub]
                                    + s_part[hwl][3][hql][k_sub];
                    s = raw * ksc_lane;
                }
                float tile_max = s;
                #pragma unroll
                for (int off = 8; off >= 1; off >>= 1) {
                    tile_max = fmaxf(tile_max, __shfl_xor_sync(0xFFFFFFFFu, tile_max, off));
                }
                const float old_max = s_rmax[hq];
                const float new_max = fmaxf(old_max, tile_max);
                const float alpha = (old_max > -1e37f) ? __expf(old_max - new_max) : 0.0f;
                const float p = (s > -1e37f) ? __expf(s - new_max) : 0.0f;
                float rsum = p;
                #pragma unroll
                for (int off = 8; off >= 1; off >>= 1) {
                    rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, off);
                }
                s_p[hq][k_sub] = __half_as_ushort(__float2half_rn(p));
                if (k_sub == 0u) {
                    s_rmax[hq] = new_max;
                    s_rsum[hq] = fmaf(s_rsum[hq], alpha, rsum);
                    s_alpha[hq] = alpha;
                }
            }
        }
        // Barrier 2/2: s_p, s_alpha, AND s_k[nbuf]/s_v[nbuf]/s_phys[nbuf]/s_ksc[nbuf] ready!
        __syncthreads();

        const float al_a = s_alpha[hw * 16u + g];
        const float al_b = s_alpha[hw * 16u + g + 8u];
        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            o_acc[nt].v[0] *= al_a; o_acc[nt].v[1] *= al_a; o_acc[nt].v[4] *= al_a; o_acc[nt].v[5] *= al_a;
            o_acc[nt].v[2] *= al_b; o_acc[nt].v[3] *= al_b; o_acc[nt].v[6] *= al_b; o_acc[nt].v[7] *= al_b;
        }
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[hw * 16u + g][k_off_lo]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_p[hw * 16u + g + 8u][k_off_lo]);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[hw * 16u + g][k_off_hi]);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_p[hw * 16u + g + 8u][k_off_hi]);
        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            const uint32_t col_c16 = (dw * 8u + nt * 2u + ldm_v_c16) ^ (ldm_v_r & 7u);
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            nc_ldmatrix_x4_trans(b0_lo, b1_lo, b0_hi, b1_hi, &s_v[buf][ldm_v_r][col_c16 << 3u]);
            st_mma_16x16x16_f16(o_acc[nt], pa0, pa1, pa2, pa3, b0_lo, b1_lo, b0_hi, b1_hi);
        }
    }

    if (!my_valid) return;
    const float inv_a = (s_rsum[hw * 16u + g] > 0.0f) ? (1.0f / s_rsum[hw * 16u + g]) : 0.0f;
    const float inv_b = (s_rsum[hw * 16u + g + 8u] > 0.0f) ? (1.0f / s_rsum[hw * 16u + g + 8u]) : 0.0f;
    float* dst_a = out + (static_cast<size_t>(my_r) * 16u + g) * 256u + d_base;
    float* dst_b = out + (static_cast<size_t>(my_r) * 16u + g + 8u) * 256u + d_base;
    #pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
        const uint32_t off = nt << 4u;
        dst_a[off + sc_c0] = o_acc[nt].v[0] * inv_a;
        dst_a[off + sc_c1] = o_acc[nt].v[1] * inv_a;
        dst_a[off + sc_c2] = o_acc[nt].v[4] * inv_a;
        dst_a[off + sc_c3] = o_acc[nt].v[5] * inv_a;
        dst_b[off + sc_c0] = o_acc[nt].v[2] * inv_b;
        dst_b[off + sc_c1] = o_acc[nt].v[3] * inv_b;
        dst_b[off + sc_c2] = o_acc[nt].v[6] * inv_b;
        dst_b[off + sc_c3] = o_acc[nt].v[7] * inv_b;
    }
}

// Wave 20B (B1): Sparse/Dense FP8-KV `n_q_heads == 16`, `block = 128`, `TILE_K = 32`.
// XOR-swizzled bank-conflict-free `s_kv[2][32][256]` (43,200 B < 48 KiB, zero opt-in, 2 CTAs/SM),
// 8x MLP parallel `lane<8` topk+page_table+scales lookup, raw FP8 `uint4` prefetch overlapped with
// both Q@K^T MMA and online softmax, hardware `cvt.rn.f16x2.e4m3x2` decode.
// Grid: (rows, 1, 1), Block: 128 (4 warps x 64 D-dims).
extern "C" __global__ __launch_bounds__(128, 4) void smalltide_nemochonk_dsa_mqa_attn_wmma_fp8_h16_sparse_t32_f32(
    float* __restrict__ out,
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_cache,
    const float* __restrict__ v_scales,
    const uint32_t* __restrict__ page_table,
    const uint32_t* __restrict__ topk_indices,
    uint32_t pos0,
    uint32_t rows,
    uint32_t topk
) {
    st_pdl_wait();
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2u;
    const uint32_t t_grp = lane & 3u;
    const uint32_t d_base = wid * 64u;

    const uint32_t pos = pos0 + r;
    const bool is_sparse = (topk_indices != nullptr) && (pos + 1u > topk);
    const uint32_t n_keys = is_sparse ? topk : (pos + 1u);
    const uint32_t n_tiles = (n_keys + 31u) >> 5u;
    if (n_tiles == 0u) return;

    __shared__ __align__(16) uint16_t s_kv[2][32][256];
    __shared__ float s_part[4][16][33];
    __shared__ uint16_t s_p[16][32];
    __shared__ uint32_t s_phys[2][32];
    __shared__ float s_ksc[2][32];
    __shared__ float s_vsc[2][32];
    __shared__ float s_rmax[16];
    __shared__ float s_rsum[16];
    __shared__ float s_alpha[16];

    const uint32_t k_off_lo = t_grp << 1u;
    const uint32_t k_off_hi = k_off_lo + 8u;
    const uint32_t sc_c0 = t_grp << 1u;
    const uint32_t sc_c1 = sc_c0 + 1u;
    const uint32_t sc_c2 = sc_c0 + 8u;
    const uint32_t sc_c3 = sc_c2 + 1u;

    uint32_t qa[4][4];
    {
        const float* q_lo_ptr = q + (static_cast<size_t>(r) * 16u + g) * 256u;
        const float* q_hi_ptr = q + (static_cast<size_t>(r) * 16u + g + 8u) * 256u;
        auto load_f16x2 = [&](const float* p, uint32_t col) -> uint32_t {
            float2 v = __ldg(reinterpret_cast<const float2*>(p + col));
            return pack_f16x2_rn(fminf(fmaxf(v.x, -65504.0f), 65504.0f), fminf(fmaxf(v.y, -65504.0f), 65504.0f));
        };
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t kl = d_base + (ks << 4u) + k_off_lo;
            const uint32_t kh = d_base + (ks << 4u) + k_off_hi;
            qa[ks][0] = load_f16x2(q_lo_ptr, kl);
            qa[ks][1] = load_f16x2(q_hi_ptr, kl);
            qa[ks][2] = load_f16x2(q_lo_ptr, kh);
            qa[ks][3] = load_f16x2(q_hi_ptr, kh);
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
    const uint4* k_u4 = reinterpret_cast<const uint4*>(k_cache);
    const uint4* v_u4 = reinterpret_cast<const uint4*>(v_cache);

    const uint32_t ld_mat = lane >> 3u;
    const uint32_t ld_row = lane & 7u;
    const uint32_t ldm_k_r = (ld_mat >> 1u) * 8u + ld_row;
    const uint32_t ldm_k_c16 = ld_mat & 1u;
    const uint32_t ldm_v_r = (ld_mat & 1u) * 8u + ld_row;
    const uint32_t ldm_v_c16 = ld_mat >> 1u;

    // 4 warps x 8 tokens/warp; 16 lanes/token x 16 B FP8 = 256 B/token exact!
    const uint32_t ld_pair = lane >> 4u;
    const uint32_t ld_c16 = lane & 15u;

    auto prefetch_k = [&](uint32_t tile, uint32_t pbuf, uint4 k_raw[4]) {
        const uint32_t i0 = tile << 5u;
        uint32_t my_phys = 0xFFFFFFFFu;
        float my_ksc = 0.0f, my_vsc = 0.0f;
        if (lane < 8u) {
            const uint32_t row = wid * 8u + lane;
            const uint32_t kv_ki = i0 + row;
            if (kv_ki < n_keys) {
                const uint32_t kv_pos = is_sparse ? __ldg(topk_row + kv_ki) : kv_ki;
                my_phys = nc_kv_phys(page_table, kv_pos);
                my_ksc = __ldg(k_scales + my_phys);
                my_vsc = __ldg(v_scales + my_phys);
            }
            s_phys[pbuf][row] = my_phys;
            s_ksc[pbuf][row] = my_ksc;
            s_vsc[pbuf][row] = my_vsc;
        }
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t src_lane = it * 2u + ld_pair;
            const uint32_t phys = __shfl_sync(0xFFFFFFFFu, my_phys, static_cast<int>(src_lane));
            k_raw[it] = (phys != 0xFFFFFFFFu)
                ? __ldg(k_u4 + static_cast<size_t>(phys) * 16u + ld_c16)
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto store_k = [&](const uint4 k_raw[4]) {
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t row = wid * 8u + it * 2u + ld_pair;
            uint4* dst = reinterpret_cast<uint4*>(s_kv[0][row]);
            const uint32_t swz_lo = (ld_c16 * 2u + 0u) ^ (row & 7u);
            const uint32_t swz_hi = (ld_c16 * 2u + 1u) ^ (row & 7u);
            const uint4 kw = k_raw[it];
            dst[swz_lo] = make_uint4(
                decode_fp8x2_half2_bits(static_cast<uint16_t>(kw.x & 0xFFFFu)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(kw.x >> 16)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(kw.y & 0xFFFFu)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(kw.y >> 16))
            );
            dst[swz_hi] = make_uint4(
                decode_fp8x2_half2_bits(static_cast<uint16_t>(kw.z & 0xFFFFu)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(kw.z >> 16)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(kw.w & 0xFFFFu)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(kw.w >> 16))
            );
        }
    };

    auto prefetch_v = [&](uint32_t pbuf, uint4 v_raw[4]) {
        uint32_t my_phys = (lane < 8u) ? s_phys[pbuf][wid * 8u + lane] : 0xFFFFFFFFu;
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t src_lane = it * 2u + ld_pair;
            const uint32_t phys = __shfl_sync(0xFFFFFFFFu, my_phys, static_cast<int>(src_lane));
            v_raw[it] = (phys != 0xFFFFFFFFu)
                ? __ldg(v_u4 + static_cast<size_t>(phys) * 16u + ld_c16)
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto store_v = [&](uint32_t pbuf, const uint4 v_raw[4]) {
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t row = wid * 8u + it * 2u + ld_pair;
            uint4* dst = reinterpret_cast<uint4*>(s_kv[1][row]);
            const uint32_t swz_lo = (ld_c16 * 2u + 0u) ^ (row & 7u);
            const uint32_t swz_hi = (ld_c16 * 2u + 1u) ^ (row & 7u);
            const uint4 vw = v_raw[it];
            half2 hvsc = __float2half2_rn(s_vsc[pbuf][row]);
            auto dec_v2 = [&](uint32_t pair) -> uint32_t {
                half2 h = __hmul2(decode_fp8x2_half2(static_cast<uint16_t>(pair)), hvsc);
                return *reinterpret_cast<const uint32_t*>(&h);
            };
            dst[swz_lo] = make_uint4(dec_v2(vw.x & 0xFFFFu), dec_v2(vw.x >> 16), dec_v2(vw.y & 0xFFFFu), dec_v2(vw.y >> 16));
            dst[swz_hi] = make_uint4(dec_v2(vw.z & 0xFFFFu), dec_v2(vw.z >> 16), dec_v2(vw.w & 0xFFFFu), dec_v2(vw.w >> 16));
        }
    };

    // Prologue: prefetch and decode K[0] into s_kv[0] + metadata[0].
    {
        uint4 k0[4];
        prefetch_k(0u, 0u, k0);
        store_k(k0);
    }

    for (uint32_t kt = 0u; kt < n_tiles; ++kt) {
        const uint32_t pbuf = kt & 1u;
        const uint32_t npbuf = pbuf ^ 1u;

        // Barrier 1/3: K[kt] & metadata[pbuf] ready; prior P@V finished reading s_kv[1]!
        __syncthreads();

        uint4 v_raw[4];
        prefetch_v(pbuf, v_raw);

        MmaTile16x16 s_tile0 = mma_zero();
        MmaTile16x16 s_tile1 = mma_zero();
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t c0 = (wid * 8u + ks * 2u + ldm_k_c16) ^ (ldm_k_r & 7u);
            uint32_t b0_lo0, b1_lo0, b0_hi0, b1_hi0;
            nc_ldmatrix_x4(b0_lo0, b1_lo0, b0_hi0, b1_hi0, &s_kv[0][ldm_k_r][c0 << 3u]);
            st_mma_16x16x16_f16(s_tile0, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3],
                                b0_lo0, b1_lo0, b0_hi0, b1_hi0);

            const uint32_t c1 = (wid * 8u + ks * 2u + ldm_k_c16) ^ ((16u + ldm_k_r) & 7u);
            uint32_t b0_lo1, b1_lo1, b0_hi1, b1_hi1;
            nc_ldmatrix_x4(b0_lo1, b1_lo1, b0_hi1, b1_hi1, &s_kv[0][16u + ldm_k_r][c1 << 3u]);
            st_mma_16x16x16_f16(s_tile1, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3],
                                b0_lo1, b1_lo1, b0_hi1, b1_hi1);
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

        store_v(pbuf, v_raw);

        // Barrier 2/3: s_part & V[kt] (s_kv[1]) ready; all warps finished reading s_kv[0]!
        __syncthreads();

        uint4 k_nxt[4];
        const bool has_nxt = (kt + 1u < n_tiles);
        if (has_nxt) {
            prefetch_k(kt + 1u, npbuf, k_nxt);
        }

        {
            const uint32_t h_base_w = wid * 4u;
            const bool valid_k = (s_phys[pbuf][lane] != 0xFFFFFFFFu);
            const float ksc_lane = valid_k ? (s_ksc[pbuf][lane] * 0.0625f) : 0.0f;
            #pragma unroll
            for (uint32_t hi = 0u; hi < 4u; ++hi) {
                const uint32_t hq = h_base_w + hi;
                float s = -3.4028234e38f;
                if (valid_k) {
                    const float raw = s_part[0][hq][lane] + s_part[1][hq][lane]
                                    + s_part[2][hq][lane] + s_part[3][hq][lane];
                    s = raw * ksc_lane;
                }
                const float tile_max = nc_wave32_max(s);
                const float old_max = s_rmax[hq];
                const float new_max = fmaxf(old_max, tile_max);
                const float alpha = (old_max > -1e37f) ? __expf(old_max - new_max) : 0.0f;
                const float p = (s > -1e37f) ? __expf(s - new_max) : 0.0f;
                const float rsum = wave32_sum(p);
                s_p[hq][lane] = __half_as_ushort(__float2half_rn(p));
                if (lane == 0u) {
                    s_rmax[hq] = new_max;
                    s_rsum[hq] = fmaf(s_rsum[hq], alpha, rsum);
                    s_alpha[hq] = alpha;
                }
            }
        }

        if (has_nxt) {
            store_k(k_nxt);
        }

        // Barrier 3/3: s_p, s_alpha, AND K[kt+1] (s_kv[0]) ready!
        __syncthreads();

        const float al_a = s_alpha[g];
        const float al_b = s_alpha[g + 8u];
        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            o_acc[nt].v[0] *= al_a; o_acc[nt].v[1] *= al_a; o_acc[nt].v[4] *= al_a; o_acc[nt].v[5] *= al_a;
            o_acc[nt].v[2] *= al_b; o_acc[nt].v[3] *= al_b; o_acc[nt].v[6] *= al_b; o_acc[nt].v[7] *= al_b;
        }
        #pragma unroll
        for (uint32_t kp = 0u; kp < 32u; kp += 16u) {
            const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[g][kp + k_off_lo]);
            const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8u][kp + k_off_lo]);
            const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[g][kp + k_off_hi]);
            const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8u][kp + k_off_hi]);
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                const uint32_t col_c16 = (wid * 8u + nt * 2u + ldm_v_c16) ^ ((kp + ldm_v_r) & 7u);
                uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
                nc_ldmatrix_x4_trans(b0_lo, b1_lo, b0_hi, b1_hi, &s_kv[1][kp + ldm_v_r][col_c16 << 3u]);
                st_mma_16x16x16_f16(o_acc[nt], pa0, pa1, pa2, pa3, b0_lo, b1_lo, b0_hi, b1_hi);
            }
        }
    }

    const float inv_a = (s_rsum[g] > 0.0f) ? (1.0f / s_rsum[g]) : 0.0f;
    const float inv_b = (s_rsum[g + 8u] > 0.0f) ? (1.0f / s_rsum[g + 8u]) : 0.0f;
    float* dst_a = out + (static_cast<size_t>(r) * 16u + g) * 256u + d_base;
    float* dst_b = out + (static_cast<size_t>(r) * 16u + g + 8u) * 256u + d_base;
    #pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
        const uint32_t off = nt << 4u;
        dst_a[off + sc_c0] = o_acc[nt].v[0] * inv_a;
        dst_a[off + sc_c1] = o_acc[nt].v[1] * inv_a;
        dst_a[off + sc_c2] = o_acc[nt].v[4] * inv_a;
        dst_a[off + sc_c3] = o_acc[nt].v[5] * inv_a;
        dst_b[off + sc_c0] = o_acc[nt].v[2] * inv_b;
        dst_b[off + sc_c1] = o_acc[nt].v[3] * inv_b;
        dst_b[off + sc_c2] = o_acc[nt].v[6] * inv_b;
        dst_b[off + sc_c3] = o_acc[nt].v[7] * inv_b;
    }
}

// Wave 17B-Fix Candidate B: Sparse/Dense `n_q_heads == 16`, `block = 128`, `TILE_K = 32`,
// 2-buffer ping-pong `cp.async.cg.shared.global.16` (V[t] overlaps Q@K^T, K[t+1] overlaps softmax+P@V!),
// XOR-swizzled bank-conflict-free SMEM = 42,688 B (41.7 KiB < 48 KiB, zero opt-in!).
extern "C" __global__ __launch_bounds__(128, 2) void smalltide_nemochonk_dsa_mqa_attn_wmma_bf16_h16_sparse_t32_f32(
    float* __restrict__ out,
    const float* __restrict__ q,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const uint32_t* __restrict__ page_table,
    const uint32_t* __restrict__ topk_indices,
    uint32_t pos0,
    uint32_t rows,
    uint32_t topk
) {
    st_pdl_wait();
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2u;
    const uint32_t t_grp = lane & 3u;
    const uint32_t d_base = wid * 64u;

    const uint32_t pos = pos0 + r;
    const bool is_sparse = (topk_indices != nullptr) && (pos + 1u > topk);
    const uint32_t n_keys = is_sparse ? topk : (pos + 1u);
    const uint32_t n_tiles = (n_keys + 31u) >> 5u;
    if (n_tiles == 0u) return;

    __shared__ __align__(16) uint16_t s_kv[2][32][256];
    __shared__ float s_part[4][16][33];
    __shared__ uint16_t s_p[16][32];
    __shared__ uint32_t s_phys[2][32];
    __shared__ float s_rmax[16];
    __shared__ float s_rsum[16];
    __shared__ float s_alpha[16];

    const uint32_t k_off_lo = t_grp << 1u;
    const uint32_t k_off_hi = k_off_lo + 8u;
    const uint32_t sc_c0 = t_grp << 1u;
    const uint32_t sc_c1 = sc_c0 + 1u;
    const uint32_t sc_c2 = sc_c0 + 8u;
    const uint32_t sc_c3 = sc_c2 + 1u;

    uint32_t qa[4][4];
    {
        const float* q_lo_ptr = q + (static_cast<size_t>(r) * 16u + g) * 256u;
        const float* q_hi_ptr = q + (static_cast<size_t>(r) * 16u + g + 8u) * 256u;
        auto load_bf16x2 = [&](const float* p, uint32_t col) -> uint32_t {
            float2 v = __ldg(reinterpret_cast<const float2*>(p + col));
            return pack_bf16x2_rne(v.x, v.y);
        };
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t kl = d_base + (ks << 4u) + k_off_lo;
            const uint32_t kh = d_base + (ks << 4u) + k_off_hi;
            qa[ks][0] = load_bf16x2(q_lo_ptr, kl);
            qa[ks][1] = load_bf16x2(q_hi_ptr, kl);
            qa[ks][2] = load_bf16x2(q_lo_ptr, kh);
            qa[ks][3] = load_bf16x2(q_hi_ptr, kh);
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
    const uint4* k_u4 = reinterpret_cast<const uint4*>(k_cache);
    const uint4* v_u4 = reinterpret_cast<const uint4*>(v_cache);

    const uint32_t ld_mat = lane >> 3u;
    const uint32_t ld_row = lane & 7u;
    const uint32_t ldm_k_r = (ld_mat >> 1u) * 8u + ld_row;
    const uint32_t ldm_k_c16 = ld_mat & 1u;
    const uint32_t ldm_v_r = (ld_mat & 1u) * 8u + ld_row;
    const uint32_t ldm_v_c16 = ld_mat >> 1u;

    // Warp-coalesced 512B/token async copies with parallel lane<8 topk+page_table lookup (8x MLP!).
    auto issue_k = [&](uint32_t tile, uint32_t pbuf) {
        const uint32_t i0 = tile << 5u;
        uint32_t my_phys = 0xFFFFFFFFu;
        if (lane < 8u) {
            const uint32_t row = wid + lane * 4u;
            const uint32_t kv_ki = i0 + row;
            if (kv_ki < n_keys) {
                const uint32_t kv_pos = is_sparse ? __ldg(topk_row + kv_ki) : kv_ki;
                my_phys = nc_kv_phys(page_table, kv_pos);
            }
            s_phys[pbuf][row] = my_phys;
        }
        #pragma unroll
        for (uint32_t it = 0u; it < 8u; ++it) {
            const uint32_t row = wid + it * 4u;
            const uint32_t phys = __shfl_sync(0xFFFFFFFFu, my_phys, static_cast<int>(it));
            uint4* dst = reinterpret_cast<uint4*>(s_kv[0][row]) + (lane ^ (row & 7u));
            if (phys != 0xFFFFFFFFu) {
                st_cp_async16(dst, k_u4 + static_cast<size_t>(phys) * 32u + lane);
            } else {
                *dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        st_cp_async_commit();
    };
    auto issue_v = [&](uint32_t pbuf) {
        uint32_t my_phys = (lane < 8u) ? s_phys[pbuf][wid + lane * 4u] : 0xFFFFFFFFu;
        #pragma unroll
        for (uint32_t it = 0u; it < 8u; ++it) {
            const uint32_t row = wid + it * 4u;
            const uint32_t phys = __shfl_sync(0xFFFFFFFFu, my_phys, static_cast<int>(it));
            uint4* dst = reinterpret_cast<uint4*>(s_kv[1][row]) + (lane ^ (row & 7u));
            if (phys != 0xFFFFFFFFu) {
                st_cp_async16(dst, v_u4 + static_cast<size_t>(phys) * 32u + lane);
            } else {
                *dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        st_cp_async_commit();
    };

    // Issue K[0] (need s_phys[0] initialized -> tiny sync? No, issue_v uses s_phys[pbuf] after Barrier 1!).
    issue_k(0u, 0u);

    for (uint32_t kt = 0u; kt < n_tiles; ++kt) {
        const uint32_t pbuf = kt & 1u;
        const uint32_t npbuf = pbuf ^ 1u;

        st_cp_async_wait(0u);
        __syncthreads(); // K[kt] & s_phys[pbuf] ready; prior P@V finished reading s_kv[1]!

        // Overlap V[kt] async load with Q @ K[kt]^T!
        issue_v(pbuf);

        MmaTile16x16 s_tile0 = mma_zero();
        MmaTile16x16 s_tile1 = mma_zero();
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t c0 = (wid * 8u + ks * 2u + ldm_k_c16) ^ (ldm_k_r & 7u);
            uint32_t b0_lo0, b1_lo0, b0_hi0, b1_hi0;
            nc_ldmatrix_x4(b0_lo0, b1_lo0, b0_hi0, b1_hi0, &s_kv[0][ldm_k_r][c0 << 3u]);
            st_mma_16x16x16_bf16(s_tile0, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3],
                                 b0_lo0, b1_lo0, b0_hi0, b1_hi0);

            const uint32_t c1 = (wid * 8u + ks * 2u + ldm_k_c16) ^ ((16u + ldm_k_r) & 7u);
            uint32_t b0_lo1, b1_lo1, b0_hi1, b1_hi1;
            nc_ldmatrix_x4(b0_lo1, b1_lo1, b0_hi1, b1_hi1, &s_kv[0][16u + ldm_k_r][c1 << 3u]);
            st_mma_16x16x16_bf16(s_tile1, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3],
                                 b0_lo1, b1_lo1, b0_hi1, b1_hi1);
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

        st_cp_async_wait(0u);
        __syncthreads(); // s_part & V[kt] ready; all warps finished reading s_kv[0]!

        // Overlap K[kt+1] async load with softmax + P @ V[kt]!
        if (kt + 1u < n_tiles) {
            issue_k(kt + 1u, npbuf);
        }

        {
            const uint32_t h_base_w = wid * 4u;
            const bool valid_k = (s_phys[pbuf][lane] != 0xFFFFFFFFu);
            #pragma unroll
            for (uint32_t hi = 0u; hi < 4u; ++hi) {
                const uint32_t hq = h_base_w + hi;
                float s = -3.4028234e38f;
                if (valid_k) {
                    const float raw = s_part[0][hq][lane] + s_part[1][hq][lane]
                                    + s_part[2][hq][lane] + s_part[3][hq][lane];
                    s = raw * 0.0625f;
                }
                const float tile_max = nc_wave32_max(s);
                const float old_max = s_rmax[hq];
                const float new_max = fmaxf(old_max, tile_max);
                const float alpha = (old_max > -1e37f) ? __expf(old_max - new_max) : 0.0f;
                const float p = (s > -1e37f) ? __expf(s - new_max) : 0.0f;
                const float rsum = wave32_sum(p);
                s_p[hq][lane] = f32_to_bf16_rne(p);
                if (lane == 0u) {
                    s_rmax[hq] = new_max;
                    s_rsum[hq] = fmaf(s_rsum[hq], alpha, rsum);
                    s_alpha[hq] = alpha;
                }
            }
        }
        __syncthreads();

        const float al_a = s_alpha[g];
        const float al_b = s_alpha[g + 8u];
        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            o_acc[nt].v[0] *= al_a; o_acc[nt].v[1] *= al_a; o_acc[nt].v[4] *= al_a; o_acc[nt].v[5] *= al_a;
            o_acc[nt].v[2] *= al_b; o_acc[nt].v[3] *= al_b; o_acc[nt].v[6] *= al_b; o_acc[nt].v[7] *= al_b;
        }
        #pragma unroll
        for (uint32_t kp = 0u; kp < 32u; kp += 16u) {
            const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[g][kp + k_off_lo]);
            const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8u][kp + k_off_lo]);
            const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[g][kp + k_off_hi]);
            const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8u][kp + k_off_hi]);
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                const uint32_t col_c16 = (wid * 8u + nt * 2u + ldm_v_c16) ^ ((kp + ldm_v_r) & 7u);
                uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
                nc_ldmatrix_x4_trans(b0_lo, b1_lo, b0_hi, b1_hi, &s_kv[1][kp + ldm_v_r][col_c16 << 3u]);
                st_mma_16x16x16_bf16(o_acc[nt], pa0, pa1, pa2, pa3, b0_lo, b1_lo, b0_hi, b1_hi);
            }
        }
    }

    const float inv_a = (s_rsum[g] > 0.0f) ? (1.0f / s_rsum[g]) : 0.0f;
    const float inv_b = (s_rsum[g + 8u] > 0.0f) ? (1.0f / s_rsum[g + 8u]) : 0.0f;
    float* dst_a = out + (static_cast<size_t>(r) * 16u + g) * 256u + d_base;
    float* dst_b = out + (static_cast<size_t>(r) * 16u + g + 8u) * 256u + d_base;
    #pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
        const uint32_t off = nt << 4u;
        dst_a[off + sc_c0] = o_acc[nt].v[0] * inv_a;
        dst_a[off + sc_c1] = o_acc[nt].v[1] * inv_a;
        dst_a[off + sc_c2] = o_acc[nt].v[4] * inv_a;
        dst_a[off + sc_c3] = o_acc[nt].v[5] * inv_a;
        dst_b[off + sc_c0] = o_acc[nt].v[2] * inv_b;
        dst_b[off + sc_c1] = o_acc[nt].v[3] * inv_b;
        dst_b[off + sc_c2] = o_acc[nt].v[6] * inv_b;
        dst_b[off + sc_c3] = o_acc[nt].v[7] * inv_b;
    }
}

// Batched native BF16 Sparse/Dense NoPE MQA Attention across `batch_size <= 8` lanes.
// Exact bit-for-bit match to looping `smalltide_nemochonk_dsa_mqa_attn_wmma_bf16_f32` per lane.
// Reuses `smalltide_nemochonk_dsa_mqa_attn_reduce_verify_batch_f32`.
// Grid: (max_w_rows, n_q_heads / 16, batch_size * max_splits), Block: 128.
extern "C" __global__ void smalltide_nemochonk_dsa_mqa_attn_wmma_bf16_verify_batch_f32(
    float* __restrict__ out,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const float* __restrict__ q,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    NcPtrBatch8 page_tables,
    NcPtrBatch8 topk_ptrs,
    NcU32Batch8 pos_starts,
    NcU32Batch8 row_starts,
    NcU32Batch8 w_rows,
    NcU32Batch8 num_splits_arr,
    uint32_t n_q_heads,
    uint32_t topk,
    uint32_t max_w_rows,
    uint32_t max_splits,
    uint32_t batch_size
) {
    st_pdl_wait();
    uint32_t r = blockIdx.x;
    uint32_t h_base = blockIdx.y * 16u;
    uint32_t b = blockIdx.z / max_splits;
    uint32_t sp = blockIdx.z - b * max_splits;
    if (b >= batch_size || r >= max_w_rows || r >= nc_u32_batch8_get(w_rows, b) || h_base >= n_q_heads) return;
    uint32_t lane_ns = nc_u32_batch8_get(num_splits_arr, b);
    if (sp >= lane_ns) return;

    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t g = lane >> 2;
    uint32_t t_grp = lane & 3u;
    uint32_t d_base = wid * 64u;

    uint32_t row_global = nc_u32_batch8_get(row_starts, b) + r;
    uint32_t pos = nc_u32_batch8_get(pos_starts, b) + r;
    const uint32_t* page_table = reinterpret_cast<const uint32_t*>(nc_ptr_batch8_get(page_tables, b));
    const uint32_t* lane_topk = reinterpret_cast<const uint32_t*>(nc_ptr_batch8_get(topk_ptrs, b));
    bool is_sparse = (lane_topk != nullptr) && (pos + 1u > topk);
    uint32_t n_keys = is_sparse ? topk : (pos + 1u);
    uint32_t n_tiles = (n_keys + 31u) >> 5;
    uint32_t tiles_per_sp = (n_tiles + lane_ns - 1u) / lane_ns;
    uint32_t tile_start = sp * tiles_per_sp;
    uint32_t tile_end = min(tile_start + tiles_per_sp, n_tiles);

    if (tile_start >= tile_end) {
        if (lane_ns > 1u && tid < 16u && (h_base + tid) < n_q_heads) {
            size_t pidx = (static_cast<size_t>(row_global) * n_q_heads + (h_base + tid)) * max_splits + sp;
            part_m[pidx] = -3.4028234e38f;
            part_l[pidx] = 0.0f;
        }
        return;
    }

    __shared__ __align__(16) uint16_t s_kv[2][32][256 + 8];
    __shared__ uint32_t s_phys[32];
    __shared__ float s_part[4][16][32];
    __shared__ uint16_t s_p[16][32 + 8];
    __shared__ float s_rmax[16];
    __shared__ float s_rsum[16];
    __shared__ float s_alpha[16];

    uint32_t k_off_lo = t_grp << 1;
    uint32_t k_off_hi = k_off_lo + 8u;
    uint32_t sc_c0 = t_grp << 1;
    uint32_t sc_c1 = sc_c0 + 1u;
    uint32_t sc_c2 = sc_c0 + 8u;
    uint32_t sc_c3 = sc_c2 + 1u;

    uint32_t qa[4][4];
    {
        uint32_t q_row_lo = h_base + g;
        uint32_t q_row_hi = q_row_lo + 8u;
        const float* q_lo_ptr = (q_row_lo < n_q_heads) ? (q + (static_cast<size_t>(row_global) * n_q_heads + q_row_lo) * 256u) : nullptr;
        const float* q_hi_ptr = (q_row_hi < n_q_heads) ? (q + (static_cast<size_t>(row_global) * n_q_heads + q_row_hi) * 256u) : nullptr;
        auto load_bf16x2 = [&](const float* p, uint32_t col) -> uint32_t {
            if (!p) return 0u;
            float2 v = __ldg(reinterpret_cast<const float2*>(p + col));
            return pack_bf16x2_rne(v.x, v.y);
        };
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            uint32_t kl = d_base + (ks << 4) + k_off_lo;
            uint32_t kh = d_base + (ks << 4) + k_off_hi;
            qa[ks][0] = load_bf16x2(q_lo_ptr, kl);
            qa[ks][1] = load_bf16x2(q_hi_ptr, kl);
            qa[ks][2] = load_bf16x2(q_lo_ptr, kh);
            qa[ks][3] = load_bf16x2(q_hi_ptr, kh);
        }
    }
    if (tid < 16u) {
        s_rmax[tid] = -3.4028234e38f;
        s_rsum[tid] = 0.0f;
    }

    MmaTile16x16 o_acc[4];
    #pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) o_acc[nt] = mma_zero();

    const uint32_t* topk_row = is_sparse ? (lane_topk + static_cast<size_t>(r) * topk) : nullptr;

    uint32_t kv_row = tid >> 2;
    uint32_t kv_col0 = (tid & 3u) * 64u;
    uint32_t ld_mat = lane >> 3;
    uint32_t ld_row = lane & 7u;
    uint32_t ldm_k_r = (ld_mat >> 1) * 8u + ld_row;
    uint32_t ldm_k_c = (ld_mat & 1u) * 8u;
    uint32_t ldm_v_r = (ld_mat & 1u) * 8u + ld_row;
    uint32_t ldm_v_c = (ld_mat >> 1) * 8u;

    for (uint32_t kt = tile_start; kt < tile_end; ++kt) {
        uint32_t i0 = kt << 5;
        uint32_t kv_ki = i0 + kv_row;
        uint32_t phys = 0xFFFFFFFFu;
        if (kv_ki < n_keys) {
            uint32_t kv_pos = is_sparse ? topk_row[kv_ki] : kv_ki;
            phys = nc_kv_phys(page_table, kv_pos);
        }
        if ((tid & 3u) == 0u) {
            s_phys[kv_row] = phys;
        }

        {
            uint4* dst4 = reinterpret_cast<uint4*>(&s_kv[0][kv_row][kv_col0]);
            if (phys == 0xFFFFFFFFu) {
                uint4 z = make_uint4(0u, 0u, 0u, 0u);
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) dst4[i] = z;
            } else {
                const uint4* ksrc4 = reinterpret_cast<const uint4*>(k_cache + static_cast<size_t>(phys) * 256u + kv_col0);
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) dst4[i] = __ldg(ksrc4 + i);
            }
        }
        __syncthreads();

        MmaTile16x16 s_tile0 = mma_zero();
        MmaTile16x16 s_tile1 = mma_zero();
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            uint32_t col = d_base + (ks << 4) + ldm_k_c;
            uint32_t b0_lo0, b1_lo0, b0_hi0, b1_hi0;
            nc_ldmatrix_x4(b0_lo0, b1_lo0, b0_hi0, b1_hi0, &s_kv[0][ldm_k_r][col]);
            st_mma_16x16x16_bf16(s_tile0, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3],
                                 b0_lo0, b1_lo0, b0_hi0, b1_hi0);

            uint32_t b0_lo1, b1_lo1, b0_hi1, b1_hi1;
            nc_ldmatrix_x4(b0_lo1, b1_lo1, b0_hi1, b1_hi1, &s_kv[0][16u + ldm_k_r][col]);
            st_mma_16x16x16_bf16(s_tile1, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3],
                                 b0_lo1, b1_lo1, b0_hi1, b1_hi1);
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

        {
            uint4* dst4 = reinterpret_cast<uint4*>(&s_kv[1][kv_row][kv_col0]);
            if (phys == 0xFFFFFFFFu) {
                uint4 z = make_uint4(0u, 0u, 0u, 0u);
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) dst4[i] = z;
            } else {
                const uint4* vsrc4 = reinterpret_cast<const uint4*>(v_cache + static_cast<size_t>(phys) * 256u + kv_col0);
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) dst4[i] = __ldg(vsrc4 + i);
            }
        }
        __syncthreads();

        {
            uint32_t h_base_w = wid * 4u;
            bool valid_k = (s_phys[lane] != 0xFFFFFFFFu);
            #pragma unroll
            for (uint32_t hi = 0u; hi < 4u; ++hi) {
                uint32_t hq = h_base_w + hi;
                float s = -3.4028234e38f;
                if (valid_k) {
                    float raw = s_part[0][hq][lane] + s_part[1][hq][lane] + s_part[2][hq][lane] + s_part[3][hq][lane];
                    s = raw * 0.0625f;
                }
                float tile_max = nc_wave32_max(s);
                float old_max = s_rmax[hq];
                float new_max = fmaxf(old_max, tile_max);
                float alpha = (old_max > -1e37f) ? expf(old_max - new_max) : 0.0f;
                float p = (s > -1e37f) ? expf(s - new_max) : 0.0f;
                float rsum = wave32_sum(p);
                s_p[hq][lane] = f32_to_bf16_rne(p);
                if (lane == 0u) {
                    s_rmax[hq] = new_max;
                    s_rsum[hq] = fmaf(s_rsum[hq], alpha, rsum);
                    s_alpha[hq] = alpha;
                }
            }
        }
        __syncthreads();

        float al_a = s_alpha[g];
        float al_b = s_alpha[g + 8u];
        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            o_acc[nt].v[0] *= al_a; o_acc[nt].v[1] *= al_a; o_acc[nt].v[4] *= al_a; o_acc[nt].v[5] *= al_a;
            o_acc[nt].v[2] *= al_b; o_acc[nt].v[3] *= al_b; o_acc[nt].v[6] *= al_b; o_acc[nt].v[7] *= al_b;
        }
        for (uint32_t kp = 0u; kp < 32u; kp += 16u) {
            uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[g][kp + k_off_lo]);
            uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8u][kp + k_off_lo]);
            uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[g][kp + k_off_hi]);
            uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8u][kp + k_off_hi]);
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                uint32_t col_base = d_base + (nt << 4);
                uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
                nc_ldmatrix_x4_trans(b0_lo, b1_lo, b0_hi, b1_hi, &s_kv[1][kp + ldm_v_r][col_base + ldm_v_c]);
                st_mma_16x16x16_bf16(o_acc[nt], pa0, pa1, pa2, pa3, b0_lo, b1_lo, b0_hi, b1_hi);
            }
        }
    }

    if (lane_ns > 1u) {
        if (tid < 16u && (h_base + tid) < n_q_heads) {
            size_t pidx = (static_cast<size_t>(row_global) * n_q_heads + (h_base + tid)) * max_splits + sp;
            part_m[pidx] = s_rmax[tid];
            part_l[pidx] = s_rsum[tid];
        }
        if ((h_base + g) < n_q_heads) {
            size_t pidx = (static_cast<size_t>(row_global) * n_q_heads + (h_base + g)) * max_splits + sp;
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
            size_t pidx = (static_cast<size_t>(row_global) * n_q_heads + (h_base + g + 8u)) * max_splits + sp;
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
            float* dst_a = out + (static_cast<size_t>(row_global) * n_q_heads + (h_base + g)) * 256u + d_base;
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
            float* dst_b = out + (static_cast<size_t>(row_global) * n_q_heads + (h_base + g + 8u)) * 256u + d_base;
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
extern "C" __global__ __launch_bounds__(512) void smalltide_nemochonk_plan_rescue(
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
extern "C" __global__ __launch_bounds__(512) void smalltide_nemochonk_moe_group_512(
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
extern "C" __global__ __launch_bounds__(512) void smalltide_nemochonk_router_topk10_group_512_f32(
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
            if (((reinterpret_cast<uintptr_t>(w_base) & 31u) == 0u) && ((wrow & 31u) == 0u)) {
                // Blackwell 256-bit EFL2 path: 4 lanes/row x 32B (2 MXFP4 blocks/lane) = 128B full cache line!
                // K=768 -> wrow=384B = 3 x 128B lines, ZERO idle lanes, 8 rows/warp x 2 passes = 16 rows/warp.
                uint32_t rg_l = lane >> 2;
                uint32_t s4 = lane & 3u;
                auto accum_blk2 = [&](uint4 w_pair_lo, uint4 w_pair_hi, uint32_t s2, uint32_t b0, float& acc) {
                    accum_blk(w_pair_lo, decode_ue8m0(s2 & 0xFFu), b0, acc);
                    accum_blk(w_pair_hi, decode_ue8m0((s2 >> 8) & 0xFFu), b0 + 1u, acc);
                };
                uint32_t row0 = n0 + rg_l;
                bool ok0 = (row0 < N);
                const uint8_t* wv0 = w_base + static_cast<size_t>(ok0 ? row0 : 0u) * wrow;
                const uint8_t* sv0 = s_base + static_cast<size_t>(ok0 ? row0 : 0u) * srow;
                uint4 w0a = zero4, w0b = zero4, w1a = zero4, w1b = zero4, w2a = zero4, w2b = zero4;
                uint32_t s0p = 0u, s1p = 0u, s2p = 0u;
                if (ok0) {
                    st_ld_efl2_256(wv0 + s4 * 32u, w0a, w0b);
                    st_ld_efl2_256(wv0 + 128u + s4 * 32u, w1a, w1b);
                    st_ld_efl2_256(wv0 + 256u + s4 * 32u, w2a, w2b);
                    s0p = __ldg(reinterpret_cast<const uint16_t*>(sv0 + s4 * 2u));
                    s1p = __ldg(reinterpret_cast<const uint16_t*>(sv0 + 8u + s4 * 2u));
                    s2p = __ldg(reinterpret_cast<const uint16_t*>(sv0 + 16u + s4 * 2u));
                }
                #pragma unroll
                for (uint32_t rg = 0u; rg < 2u; ++rg) {
                    uint32_t out_row = n0 + rg * 8u + rg_l;
                    uint4 nw0a = zero4, nw0b = zero4, nw1a = zero4, nw1b = zero4, nw2a = zero4, nw2b = zero4;
                    uint32_t ns0p = 0u, ns1p = 0u, ns2p = 0u;
                    if (rg == 0u) {
                        uint32_t nxt_row = out_row + 8u;
                        bool ok_nxt = (nxt_row < N);
                        if (ok_nxt) {
                            const uint8_t* wvn = w_base + static_cast<size_t>(nxt_row) * wrow;
                            const uint8_t* svn = s_base + static_cast<size_t>(nxt_row) * srow;
                            st_ld_efl2_256(wvn + s4 * 32u, nw0a, nw0b);
                            st_ld_efl2_256(wvn + 128u + s4 * 32u, nw1a, nw1b);
                            st_ld_efl2_256(wvn + 256u + s4 * 32u, nw2a, nw2b);
                            ns0p = __ldg(reinterpret_cast<const uint16_t*>(svn + s4 * 2u));
                            ns1p = __ldg(reinterpret_cast<const uint16_t*>(svn + 8u + s4 * 2u));
                            ns2p = __ldg(reinterpret_cast<const uint16_t*>(svn + 16u + s4 * 2u));
                        }
                    }
                    float acc = 0.0f;
                    if (out_row < N) {
                        accum_blk2(w0a, w0b, s0p, s4 * 2u, acc);
                        accum_blk2(w1a, w1b, s1p, 8u + s4 * 2u, acc);
                        accum_blk2(w2a, w2b, s2p, 16u + s4 * 2u, acc);
                    }
                    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
                    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
                    float out_v = 0.0f;
                    if (s4 == 0u && out_row < N) {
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
                            uint32_t b8 = __ballot_sync(0xFFFFFFFFu, s4 == 0u && out_row < N && out_v > sparse_eps);
                            uint32_t m8 = 0u;
                            #pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) {
                                m8 |= (((b8 >> (j * 4u)) & 1u) << j);
                            }
                            m16_acc |= static_cast<uint16_t>(m8 << (rg * 8u));
                        }
                    }
                    w0a = nw0a; w0b = nw0b; w1a = nw1a; w1b = nw1b; w2a = nw2a; w2b = nw2b;
                    s0p = ns0p; s1p = ns1p; s2p = ns2p;
                }
            } else {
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
    if ((n_blk & 7u) == 0u && n_blk > 0u && ((reinterpret_cast<uintptr_t>(w_base) & 31u) == 0u) && ((wrow & 31u) == 0u)) {
        // Blackwell 256-bit EFL2 path: 4 lanes x 32B (2 MXFP4 blocks/lane) = 8 consecutive blocks (128B full line)!
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        uint4 vla = zero4, vlb = zero4, vha = zero4, vhb = zero4;
        if (blo) st_ld_efl2_256(w_lo + t4 * 32u, vla, vlb);
        if (bhi) st_ld_efl2_256(w_hi + t4 * 32u, vha, vhb);
        uint2 sl8 = blo ? __ldg(reinterpret_cast<const uint2*>(s_lo)) : make_uint2(0u, 0u);
        uint2 sh8 = bhi ? __ldg(reinterpret_cast<const uint2*>(s_hi)) : make_uint2(0u, 0u);
        for (uint32_t b = 0u; b < n_blk; b += 8u) {
            // Each thread holds 2 consecutive blocks (`vla` = blk 2*t4, `vlb` = blk 2*t4+1).
            // Transpose 4x4 on blocks {0,2,4,6} and {1,3,5,7} directly -> exact 4-shuffle transpose!
            uint32_t wl0, wl2, wl4, wl6, wh0, wh2, wh4, wh6;
            uint32_t wl1, wl3, wl5, wl7, wh1, wh3, wh5, wh7;
            nc_transpose_4x4_u32(vla.x, vla.y, vla.z, vla.w, t4, wl0, wl2, wl4, wl6);
            nc_transpose_4x4_u32(vha.x, vha.y, vha.z, vha.w, t4, wh0, wh2, wh4, wh6);
            nc_transpose_4x4_u32(vlb.x, vlb.y, vlb.z, vlb.w, t4, wl1, wl3, wl5, wl7);
            nc_transpose_4x4_u32(vhb.x, vhb.y, vhb.z, vhb.w, t4, wh1, wh3, wh5, wh7);

            run_mma_blk(wl0, wh0, decode_ue8m0(sl8.x & 0xFFu), decode_ue8m0(sh8.x & 0xFFu), b + 0u);
            run_mma_blk(wl1, wh1, decode_ue8m0((sl8.x >> 8) & 0xFFu), decode_ue8m0((sh8.x >> 8) & 0xFFu), b + 1u);
            run_mma_blk(wl2, wh2, decode_ue8m0((sl8.x >> 16) & 0xFFu), decode_ue8m0((sh8.x >> 16) & 0xFFu), b + 2u);
            run_mma_blk(wl3, wh3, decode_ue8m0(sl8.x >> 24), decode_ue8m0(sh8.x >> 24), b + 3u);
            run_mma_blk(wl4, wh4, decode_ue8m0(sl8.y & 0xFFu), decode_ue8m0(sh8.y & 0xFFu), b + 4u);
            run_mma_blk(wl5, wh5, decode_ue8m0((sl8.y >> 8) & 0xFFu), decode_ue8m0((sh8.y >> 8) & 0xFFu), b + 5u);
            run_mma_blk(wl6, wh6, decode_ue8m0((sl8.y >> 16) & 0xFFu), decode_ue8m0((sh8.y >> 16) & 0xFFu), b + 6u);
            run_mma_blk(wl7, wh7, decode_ue8m0(sl8.y >> 24), decode_ue8m0(sh8.y >> 24), b + 7u);

            uint32_t bn = b + 8u;
            if (bn < n_blk) {
                uint32_t woff_n = (bn << 4) + t4 * 32u;
                if (blo) st_ld_efl2_256(w_lo + woff_n, vla, vlb);
                if (bhi) st_ld_efl2_256(w_hi + woff_n, vha, vhb);
                sl8 = blo ? __ldg(reinterpret_cast<const uint2*>(s_lo + bn)) : make_uint2(0u, 0u);
                sh8 = bhi ? __ldg(reinterpret_cast<const uint2*>(s_hi + bn)) : make_uint2(0u, 0u);
            }
        }
    } else if ((n_blk & 3u) == 0u && n_blk > 0u) {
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
    float v_lo2 = 0.0f, v_lo3 = 0.0f, v_hi2 = 0.0f, v_hi3 = 0.0f;
    if (blo) {
        if (m0 < np) v_lo0 = write_elem(m0, nl, c.v[0]);
        if (m1 < np) v_lo1 = write_elem(m1, nl, c.v[1]);
        if (!skip_hi) {
            if (m2 < np) v_lo2 = write_elem(m2, nl, c.v[4]);
            if (m3 < np) v_lo3 = write_elem(m3, nl, c.v[5]);
        }
    }
    if (bhi) {
        if (m0 < np) v_hi0 = write_elem(m0, nh, c.v[2]);
        if (m1 < np) v_hi1 = write_elem(m1, nh, c.v[3]);
        if (!skip_hi) {
            if (m2 < np) v_hi2 = write_elem(m2, nh, c.v[6]);
            if (m3 < np) v_hi3 = write_elem(m3, nh, c.v[7]);
        }
    }
    if constexpr (IS_W1) {
        if (nz_bm16 != nullptr && np_all <= 16u && N == 4096u) {
            uint32_t act_lo = (blo && ((m0 < np && v_lo0 > sparse_eps) || (m1 < np && v_lo1 > sparse_eps)
                || (!skip_hi && ((m2 < np && v_lo2 > sparse_eps) || (m3 < np && v_lo3 > sparse_eps))))) ? 1u : 0u;
            uint32_t act_hi = (bhi && ((m0 < np && v_hi0 > sparse_eps) || (m1 < np && v_hi1 > sparse_eps)
                || (!skip_hi && ((m2 < np && v_hi2 > sparse_eps) || (m3 < np && v_hi3 > sparse_eps))))) ? 1u : 0u;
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

extern "C" __global__ __launch_bounds__(512) void smalltide_nemochonk_moe_group_512_p32(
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

extern "C" __global__ __launch_bounds__(512) void smalltide_nemochonk_moe_group_512_p64(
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

                const bool w2_efl2 = (TILE_COLS == 64u) && ((hidden & 63u) == 0u)
                    && ((reinterpret_cast<uintptr_t>(w2_base) & 31u) == 0u);

                // Register-only 8x8 u32 transpose inside each 8-lane sub-warp (col_tid = lane & 7).
                // On input, lane c holds 8 u32 words (row c, cols 0..7) in `w[0..7]`.
                // On output, lane c holds 8 u32 words (rows 0..7, col c) in `w[0..7]`.
                auto transpose_8x8_sub = [&](uint32_t w[8]) {
                    if constexpr (LANES_PER_K == 8u) {
                        uint32_t c = col_tid;
                        uint32_t p1 = c & 1u;
                        #pragma unroll
                        for (uint32_t r = 0u; r < 8u; r += 2u) {
                            uint32_t send = p1 ? w[r] : w[r + 1u];
                            uint32_t recv = __shfl_xor_sync(0xFFFFFFFFu, send, 1);
                            if (p1) w[r] = recv; else w[r + 1u] = recv;
                        }
                        uint32_t p2 = (c >> 1) & 1u;
                        #pragma unroll
                        for (uint32_t r = 0u; r < 4u; ++r) {
                            uint32_t r0 = ((r & 2u) << 1) | (r & 1u);
                            uint32_t r1 = r0 | 2u;
                            uint32_t send = p2 ? w[r0] : w[r1];
                            uint32_t recv = __shfl_xor_sync(0xFFFFFFFFu, send, 2);
                            if (p2) w[r0] = recv; else w[r1] = recv;
                        }
                        uint32_t p4 = (c >> 2) & 1u;
                        #pragma unroll
                        for (uint32_t r = 0u; r < 4u; ++r) {
                            uint32_t send = p4 ? w[r] : w[r + 4u];
                            uint32_t recv = __shfl_xor_sync(0xFFFFFFFFu, send, 4);
                            if (p4) w[r] = recv; else w[r + 4u] = recv;
                        }
                    }
                };

                if (r_cnt == 1u) {
                    // Exact factored UE8M0 group scaling (power-of-2 sc[0..7] constant per 32-elem group ->
                    // 0 inner-loop fmuls!) + 8-neuron 256-bit EFL2 batching on Blackwell (`TILE_COLS == 64`).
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
                    if (w2_efl2) {
                        const uint32_t sub_base = sub * 8u;
                        const size_t w2_tile_off = static_cast<size_t>(tile_col0 >> 1);
                        for (; idx + (8u * SUBS - 1u) < w_end; idx += 8u * SUBS) {
                            uint32_t k_mine = k_chunk + static_cast<uint32_t>(smem.nz_k[idx + col_tid * SUBS + sub]);
                            uint4 lo, hi;
                            st_ld_efl2_256(w2_base + static_cast<size_t>(k_mine) * w2_k_stride + w2_tile_off, lo, hi);
                            float m_mine = __half2float(__ldg(mid0 + k_mine));
                            uint32_t w8[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
                            transpose_8x8_sub(w8);
                            #pragma unroll
                            for (uint32_t s = 0u; s < 8u; ++s) {
                                uint32_t ks = __shfl_sync(0xFFFFFFFFu, k_mine, sub_base + s);
                                float ms = __shfl_sync(0xFFFFFFFFu, m_mine, sub_base + s);
                                accum_single(w8[s], ks, ms);
                            }
                        }
                    } else {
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
                    if (w2_efl2) {
                        const uint32_t sub_base = sub * 8u;
                        const size_t w2_tile_off = static_cast<size_t>(tile_col0 >> 1);
                        for (; idx + (8u * SUBS - 1u) < w_end; idx += 8u * SUBS) {
                            uint32_t k_mine = k_chunk + static_cast<uint32_t>(smem.nz_k[idx + col_tid * SUBS + sub]);
                            uint4 lo, hi;
                            st_ld_efl2_256(w2_base + static_cast<size_t>(k_mine) * w2_k_stride + w2_tile_off, lo, hi);
                            uint32_t w8[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
                            transpose_8x8_sub(w8);
                            #pragma unroll
                            for (uint32_t s = 0u; s < 8u; ++s) {
                                uint32_t ks = __shfl_sync(0xFFFFFFFFu, k_mine, sub_base + s);
                                float ms0 = __half2float(__ldg(mid0 + ks));
                                float ms1 = __half2float(__ldg(mid1 + ks));
                                float ms2 = (r_cnt > 2u) ? __half2float(__ldg(mid2 + ks)) : 0.0f;
                                float ms3 = (r_cnt > 3u) ? __half2float(__ldg(mid3 + ks)) : 0.0f;
                                accum_multi(w8[s], ks, ms0, ms1, ms2, ms3);
                            }
                        }
                    } else {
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

// 128B-coalesced `N_TILE = 256` (`grid.y = 3` for H=768) neuron-major sparse W2 kernel (Wave 20D):
// - ALL 32 lanes of each warp read ONE contiguous 128-byte cache line (`lane * 4B = uint32_t`,
//   8 MXFP4 weights / 8 output cols per lane) of a single UNIFORM active neuron `k`!
//   Zero `transpose_8x8_sub`, zero inner-loop warp shuffles, zero `L2::256B` sector over-prefetch!
// - Consumes the W1 union `nz_bm16` bitmask for ALL `np <= 16` (no `mid16` rescan!).
// - `r_step = 4` (32 FP32 acc regs vs 64 in Wave 20A) -> `REG <= 80`, `3 CTAs/SM` (24 warps/SM),
//   `STACK: 0, LOCAL: 0`!
// - Single-pass `W2` with `L2::evict_first` for all `np <= 4` (~95% of active experts at C=1..8);
//   for `np = 5..16`, earlier passes keep `W2` warm in L2 (`L2::128B` without `evict_first`) and
//   only the final pass evicts, with warp-uniform skip when all `r_cnt` activations at `k` are zero.
// - 4-wide batched `W2` loads for 4x DRAM MLP in both `np == 1` and `np >= 2` paths!
// - Static SMEM = 8,288 B -> max occupancy.
__device__ __forceinline__ uint32_t st_ld_w2_128_u32(const uint32_t* p, bool evict_l2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    if (evict_l2) {
        return st_ld_efl2_u32(p);
    }
    uint32_t v;
    asm("ld.global.nc.L1::evict_first.L2::128B.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#else
    (void)evict_l2;
    return __ldg(p);
#endif
}

template <uint32_t TILE_COLS = 256u>
__device__ __forceinline__ void nc_moe_w2_neuron_major_coalesced(
    float* __restrict__ tmp,
    const __half* __restrict__ mid16,
    const uint8_t* __restrict__ slab,
    const ExpertSlabHeaderGpu* __restrict__ hdr,
    const uint32_t* __restrict__ exp_pairs,
    uint32_t np,
    uint32_t hidden,
    uint32_t inter,
    const uint16_t* __restrict__ nz_bm16_wi
) {
    constexpr uint32_t LANES_PER_K = TILE_COLS / 8u; // 32 for 256, 16 for 128
    constexpr uint32_t SUBS = 32u / LANES_PER_K;     // 1 for 256, 2 for 128
    constexpr uint32_t F4_COLS = TILE_COLS / 4u;     // 64 for 256, 32 for 128
    constexpr uint32_t R_STEP = 4u;

    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;

    __shared__ uint32_t s_warp_cnt[8];
    __shared__ uint32_t s_qrs[4];
    __shared__ uint64_t s_mid_ptrs[4];
    __shared__ uint64_t s_u_ptrs[4];
    __shared__ union {
        uint16_t nz_k[4096];
        float4 red4[8][F4_COLS];
    } smem;
    if (tid == 0u) {
        s_u_ptrs[0] = reinterpret_cast<uint64_t>(tmp);
        s_u_ptrs[1] = reinterpret_cast<uint64_t>(mid16);
        s_u_ptrs[2] = reinterpret_cast<uint64_t>(exp_pairs);
        s_u_ptrs[3] = reinterpret_cast<uint64_t>(nz_bm16_wi);
    }
    __syncthreads();

    uint32_t col_tid = lane & (LANES_PER_K - 1u);
    uint32_t sub = lane / LANES_PER_K;
    uint32_t tile_col0 = blockIdx.y * TILE_COLS;
    uint32_t col_out = tile_col0 + col_tid * 8u;
    bool col_ok = (col_out < hidden);
    const uint8_t* w2_col_base = slab + hdr->w2_weight_offset + (col_out >> 1);
    const uint8_t* s2_col_base = slab + hdr->w2_scale_offset + col_out;
    uint32_t w2_k_stride = hidden >> 1;
    uint32_t s2_g_stride = hidden;

    auto load_sc_u2 = [&](uint32_t g) -> uint2 {
        return __ldg(reinterpret_cast<const uint2*>(s2_col_base + static_cast<size_t>(g) * s2_g_stride));
    };
    auto sc_at = [](uint2 raw_s, uint32_t j) -> float {
        uint32_t word = (j < 4u) ? raw_s.x : raw_s.y;
        return decode_ue8m0((word >> ((j & 3u) * 8u)) & 0xFFu);
    };

    auto build_nz_from_bm = [&]() -> uint32_t {
        uint32_t k_rel = tid * 16u;
        const uint16_t* bm_p = reinterpret_cast<const uint16_t*>(s_u_ptrs[3]);
        uint32_t mask16 = static_cast<uint32_t>(__ldg(bm_p + tid));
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
        return nnz;
    };

    auto flush_row = [&](uint32_t qr, const float acc[8]) {
        if (col_ok) {
            smem.red4[wid][col_tid * 2u + 0u] = make_float4(acc[0], acc[1], acc[2], acc[3]);
            smem.red4[wid][col_tid * 2u + 1u] = make_float4(acc[4], acc[5], acc[6], acc[7]);
        }
        __syncthreads();
        if (tid < F4_COLS) {
            uint32_t out_c = tile_col0 + tid * 4u;
            if (out_c < hidden) {
                float4 sum = smem.red4[0][tid];
                #pragma unroll 1
                for (uint32_t w = 1u; w < 8u; ++w) {
                    float4 sv = smem.red4[w][tid];
                    sum.x += sv.x; sum.y += sv.y; sum.z += sv.z; sum.w += sv.w;
                }
                float* tmp_p = reinterpret_cast<float*>(s_u_ptrs[0]);
                *reinterpret_cast<float4*>(tmp_p + static_cast<size_t>(qr) * hidden + out_c) = sum;
            }
        }
        __syncthreads();
    };

    auto zero_row = [&](uint32_t qr) {
        if (tid < F4_COLS) {
            uint32_t out_c = tile_col0 + tid * 4u;
            if (out_c < hidden) {
                float* tmp_p = reinterpret_cast<float*>(s_u_ptrs[0]);
                *reinterpret_cast<float4*>(tmp_p + static_cast<size_t>(qr) * hidden + out_c) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
    };

    const bool use_bm = (nz_bm16_wi != nullptr && np <= 16u && inter == 4096u);

    for (uint32_t r_base = 0u; r_base < np; r_base += R_STEP) {
        uint32_t r_cnt = min(R_STEP, np - r_base);
        bool evict_l2 = (r_base + R_STEP >= np);
        bool check_slice_nz = (use_bm && np > R_STEP);
        if (tid < r_cnt) {
            uint32_t qr = __ldg(reinterpret_cast<const uint32_t*>(s_u_ptrs[2]) + r_base + tid);
            s_qrs[tid] = qr;
            s_mid_ptrs[tid] = reinterpret_cast<uint64_t>(
                reinterpret_cast<const __half*>(s_u_ptrs[1]) + static_cast<size_t>(qr) * inter);
        }
        __syncthreads();

        auto get_mid = [&](uint32_t r) -> const __half* {
            return reinterpret_cast<const __half*>(s_mid_ptrs[r]);
        };

        float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float acc2[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float acc3[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        bool any_nz = false;
        uint32_t cur_g = 0xFFFFFFFFu;
        uint2 raw_s = make_uint2(0u, 0u);

        for (uint32_t k_chunk = 0u; k_chunk < inter; k_chunk += 4096u) {
            uint32_t nnz = 0u;
            if (use_bm && k_chunk == 0u) {
                nnz = build_nz_from_bm();
            } else {
                uint32_t chunk_len = min(4096u, inter - k_chunk);
                uint32_t k_rel = tid * 16u;
                uint32_t mask16 = 0u;
                if (k_rel < chunk_len) {
                    uint32_t k_abs = k_chunk + k_rel;
                    #pragma unroll
                    for (uint32_t u = 0u; u < 2u; ++u) {
                        uint32_t off = u * 8u;
                        if (k_rel + off < chunk_len) {
                            uint4 om = __ldg(reinterpret_cast<const uint4*>(get_mid(0u) + k_abs + off));
                            if (r_cnt > 1u) {
                                uint4 v = __ldg(reinterpret_cast<const uint4*>(get_mid(1u) + k_abs + off));
                                om.x |= v.x; om.y |= v.y; om.z |= v.z; om.w |= v.w;
                            }
                            if (r_cnt > 2u) {
                                uint4 v = __ldg(reinterpret_cast<const uint4*>(get_mid(2u) + k_abs + off));
                                om.x |= v.x; om.y |= v.y; om.z |= v.z; om.w |= v.w;
                            }
                            if (r_cnt > 3u) {
                                uint4 v = __ldg(reinterpret_cast<const uint4*>(get_mid(3u) + k_abs + off));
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
                uint32_t warp_off = 0u;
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
            }

            if (nnz == 0u) continue;
            any_nz = true;

            uint32_t per_warp = ((nnz + (8u * SUBS - 1u)) / (8u * SUBS)) * SUBS;
            uint32_t w_beg = min(wid * per_warp, nnz);
            uint32_t w_end = min(w_beg + per_warp, nnz);

            if (col_ok && w_beg < w_end) {
                if (r_cnt == 1u) {
                    const __half* mid0 = get_mid(0u);
                    // Reuse `acc1` as group accumulator `g0` -> 0 extra registers over `r_step = 4`!
                    auto accum1 = [&](uint32_t w8, uint32_t k, float m0) {
                        uint32_t g = k >> 5;
                        if (g != cur_g) {
                            if (cur_g != 0xFFFFFFFFu) {
                                #pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j) {
                                    acc0[j] = fmaf(acc1[j], sc_at(raw_s, j), acc0[j]);
                                    acc1[j] = 0.0f;
                                }
                            }
                            cur_g = g;
                            raw_s = load_sc_u2(g);
                        }
                        float4 ev, od;
                        e2m1x8(w8, ev, od);
                        acc1[0] = fmaf(m0, ev.x, acc1[0]); acc1[1] = fmaf(m0, od.x, acc1[1]);
                        acc1[2] = fmaf(m0, ev.y, acc1[2]); acc1[3] = fmaf(m0, od.y, acc1[3]);
                        acc1[4] = fmaf(m0, ev.z, acc1[4]); acc1[5] = fmaf(m0, od.z, acc1[5]);
                        acc1[6] = fmaf(m0, ev.w, acc1[6]); acc1[7] = fmaf(m0, od.w, acc1[7]);
                    };
                    uint32_t idx = w_beg;
                    for (; idx + (4u * SUBS - 1u) < w_end; idx += 4u * SUBS) {
                        uint32_t ka = k_chunk + static_cast<uint32_t>(smem.nz_k[idx + sub]);
                        uint32_t kb = k_chunk + static_cast<uint32_t>(smem.nz_k[idx + SUBS + sub]);
                        uint32_t kc = k_chunk + static_cast<uint32_t>(smem.nz_k[idx + 2u * SUBS + sub]);
                        uint32_t kd = k_chunk + static_cast<uint32_t>(smem.nz_k[idx + 3u * SUBS + sub]);
                        uint32_t wa = st_ld_w2_128_u32(reinterpret_cast<const uint32_t*>(w2_col_base + static_cast<size_t>(ka) * w2_k_stride), evict_l2);
                        uint32_t wb = st_ld_w2_128_u32(reinterpret_cast<const uint32_t*>(w2_col_base + static_cast<size_t>(kb) * w2_k_stride), evict_l2);
                        uint32_t wc = st_ld_w2_128_u32(reinterpret_cast<const uint32_t*>(w2_col_base + static_cast<size_t>(kc) * w2_k_stride), evict_l2);
                        uint32_t wd = st_ld_w2_128_u32(reinterpret_cast<const uint32_t*>(w2_col_base + static_cast<size_t>(kd) * w2_k_stride), evict_l2);
                        float ma = __half2float(__ldg(mid0 + ka));
                        float mb = __half2float(__ldg(mid0 + kb));
                        float mc = __half2float(__ldg(mid0 + kc));
                        float md = __half2float(__ldg(mid0 + kd));
                        accum1(wa, ka, ma); accum1(wb, kb, mb); accum1(wc, kc, mc); accum1(wd, kd, md);
                    }
                    for (; idx < w_end; idx += SUBS) {
                        uint32_t mi = idx + sub;
                        if (mi < w_end) {
                            uint32_t k = k_chunk + static_cast<uint32_t>(smem.nz_k[mi]);
                            uint32_t w8 = st_ld_w2_128_u32(reinterpret_cast<const uint32_t*>(w2_col_base + static_cast<size_t>(k) * w2_k_stride), evict_l2);
                            accum1(w8, k, __half2float(__ldg(mid0 + k)));
                        }
                    }
                    if (cur_g != 0xFFFFFFFFu) {
                        #pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            acc0[j] = fmaf(acc1[j], sc_at(raw_s, j), acc0[j]);
                            acc1[j] = 0.0f;
                        }
                        cur_g = 0xFFFFFFFFu;
                    }
                } else {
                    auto accum_multi_w = [&](uint32_t w8, uint32_t k) {
                        uint32_t g = k >> 5;
                        if (g != cur_g) {
                            cur_g = g;
                            raw_s = load_sc_u2(g);
                        }
                        float4 ev, od;
                        e2m1x8(w8, ev, od);
                        ev.x *= sc_at(raw_s, 0u); od.x *= sc_at(raw_s, 1u);
                        ev.y *= sc_at(raw_s, 2u); od.y *= sc_at(raw_s, 3u);
                        ev.z *= sc_at(raw_s, 4u); od.z *= sc_at(raw_s, 5u);
                        ev.w *= sc_at(raw_s, 6u); od.w *= sc_at(raw_s, 7u);
                        float m0 = __half2float(__ldg(get_mid(0u) + k));
                        acc0[0] = fmaf(m0, ev.x, acc0[0]); acc0[1] = fmaf(m0, od.x, acc0[1]);
                        acc0[2] = fmaf(m0, ev.y, acc0[2]); acc0[3] = fmaf(m0, od.y, acc0[3]);
                        acc0[4] = fmaf(m0, ev.z, acc0[4]); acc0[5] = fmaf(m0, od.z, acc0[5]);
                        acc0[6] = fmaf(m0, ev.w, acc0[6]); acc0[7] = fmaf(m0, od.w, acc0[7]);
                        float m1 = __half2float(__ldg(get_mid(1u) + k));
                        acc1[0] = fmaf(m1, ev.x, acc1[0]); acc1[1] = fmaf(m1, od.x, acc1[1]);
                        acc1[2] = fmaf(m1, ev.y, acc1[2]); acc1[3] = fmaf(m1, od.y, acc1[3]);
                        acc1[4] = fmaf(m1, ev.z, acc1[4]); acc1[5] = fmaf(m1, od.z, acc1[5]);
                        acc1[6] = fmaf(m1, ev.w, acc1[6]); acc1[7] = fmaf(m1, od.w, acc1[7]);
                        if (r_cnt > 2u) {
                            float m2 = __half2float(__ldg(get_mid(2u) + k));
                            acc2[0] = fmaf(m2, ev.x, acc2[0]); acc2[1] = fmaf(m2, od.x, acc2[1]);
                            acc2[2] = fmaf(m2, ev.y, acc2[2]); acc2[3] = fmaf(m2, od.y, acc2[3]);
                            acc2[4] = fmaf(m2, ev.z, acc2[4]); acc2[5] = fmaf(m2, od.z, acc2[5]);
                            acc2[6] = fmaf(m2, ev.w, acc2[6]); acc2[7] = fmaf(m2, od.w, acc2[7]);
                        }
                        if (r_cnt > 3u) {
                            float m3 = __half2float(__ldg(get_mid(3u) + k));
                            acc3[0] = fmaf(m3, ev.x, acc3[0]); acc3[1] = fmaf(m3, od.x, acc3[1]);
                            acc3[2] = fmaf(m3, ev.y, acc3[2]); acc3[3] = fmaf(m3, od.y, acc3[3]);
                            acc3[4] = fmaf(m3, ev.z, acc3[4]); acc3[5] = fmaf(m3, od.z, acc3[5]);
                            acc3[6] = fmaf(m3, ev.w, acc3[6]); acc3[7] = fmaf(m3, od.w, acc3[7]);
                        }
                    };
                    auto k_any_nz = [&](uint32_t k) -> bool {
                        __half h0 = __ldg(get_mid(0u) + k);
                        uint16_t ab = *reinterpret_cast<const uint16_t*>(&h0);
                        __half h1 = __ldg(get_mid(1u) + k);
                        ab |= *reinterpret_cast<const uint16_t*>(&h1);
                        if (r_cnt > 2u) { __half h2 = __ldg(get_mid(2u) + k); ab |= *reinterpret_cast<const uint16_t*>(&h2); }
                        if (r_cnt > 3u) { __half h3 = __ldg(get_mid(3u) + k); ab |= *reinterpret_cast<const uint16_t*>(&h3); }
                        return (ab & 0x7FFFu) != 0u;
                    };

                    if (!check_slice_nz) {
                        // Exact bitmask for r_cnt in 2..4 (~95% of decode experts): 2-wide DRAM prefetch (REG<=80, STACK:0).
                        uint32_t idx = w_beg;
                        for (; idx + (2u * SUBS - 1u) < w_end; idx += 2u * SUBS) {
                            uint32_t ka = k_chunk + static_cast<uint32_t>(smem.nz_k[idx + sub]);
                            uint32_t kb = k_chunk + static_cast<uint32_t>(smem.nz_k[idx + SUBS + sub]);
                            uint32_t wa = st_ld_w2_128_u32(reinterpret_cast<const uint32_t*>(w2_col_base + static_cast<size_t>(ka) * w2_k_stride), evict_l2);
                            uint32_t wb = st_ld_w2_128_u32(reinterpret_cast<const uint32_t*>(w2_col_base + static_cast<size_t>(kb) * w2_k_stride), evict_l2);
                            accum_multi_w(wa, ka);
                            accum_multi_w(wb, kb);
                        }
                        for (; idx < w_end; idx += SUBS) {
                            uint32_t mi = idx + sub;
                            if (mi < w_end) {
                                uint32_t k = k_chunk + static_cast<uint32_t>(smem.nz_k[mi]);
                                uint32_t w8 = st_ld_w2_128_u32(reinterpret_cast<const uint32_t*>(w2_col_base + static_cast<size_t>(k) * w2_k_stride), evict_l2);
                                accum_multi_w(w8, k);
                            }
                        }
                    } else {
                        // Union bitmask for np = 5..16: warp-uniform skip zero rows, 2-wide DRAM prefetch (REG<=80, STACK:0).
                        uint32_t idx = w_beg;
                        for (; idx + (2u * SUBS - 1u) < w_end; idx += 2u * SUBS) {
                            uint32_t ka = k_chunk + static_cast<uint32_t>(smem.nz_k[idx + sub]);
                            uint32_t kb = k_chunk + static_cast<uint32_t>(smem.nz_k[idx + SUBS + sub]);
                            bool ba = k_any_nz(ka);
                            bool bb = k_any_nz(kb);
                            uint32_t wa = ba ? st_ld_w2_128_u32(reinterpret_cast<const uint32_t*>(w2_col_base + static_cast<size_t>(ka) * w2_k_stride), evict_l2) : 0u;
                            uint32_t wb = bb ? st_ld_w2_128_u32(reinterpret_cast<const uint32_t*>(w2_col_base + static_cast<size_t>(kb) * w2_k_stride), evict_l2) : 0u;
                            if (ba) accum_multi_w(wa, ka);
                            if (bb) accum_multi_w(wb, kb);
                        }
                        for (; idx < w_end; idx += SUBS) {
                            uint32_t mi = idx + sub;
                            if (mi < w_end) {
                                uint32_t k = k_chunk + static_cast<uint32_t>(smem.nz_k[mi]);
                                if (k_any_nz(k)) {
                                    uint32_t w8 = st_ld_w2_128_u32(reinterpret_cast<const uint32_t*>(w2_col_base + static_cast<size_t>(k) * w2_k_stride), evict_l2);
                                    accum_multi_w(w8, k);
                                }
                            }
                        }
                    }
                }
            }
            if (k_chunk + 4096u < inter) __syncthreads();
        }

        if (!any_nz) {
            for (uint32_t r = 0u; r < r_cnt; ++r) zero_row(s_qrs[r]);
            if (r_base + R_STEP < np) __syncthreads();
            continue;
        }
        // Warp-level reduce across SUBS (no-op when SUBS == 1, i.e. TILE_COLS == 256!)
        if constexpr (SUBS > 1u) {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                acc0[j] += __shfl_xor_sync(0xFFFFFFFFu, acc0[j], LANES_PER_K);
                if (r_cnt > 1u) acc1[j] += __shfl_xor_sync(0xFFFFFFFFu, acc1[j], LANES_PER_K);
                if (r_cnt > 2u) acc2[j] += __shfl_xor_sync(0xFFFFFFFFu, acc2[j], LANES_PER_K);
                if (r_cnt > 3u) acc3[j] += __shfl_xor_sync(0xFFFFFFFFu, acc3[j], LANES_PER_K);
            }
        }
        __syncthreads();
        flush_row(s_qrs[0], acc0);
        if (r_cnt > 1u) flush_row(s_qrs[1], acc1);
        if (r_cnt > 2u) flush_row(s_qrs[2], acc2);
        if (r_cnt > 3u) flush_row(s_qrs[3], acc3);
    }
}

// Tiny zero-SMEM, low-register row-major fallback for legacy non-v1 slabs inside `bm128`/`bm256`,
// keeping the fast neuron-major path at `SHARED: 8,288 B`, `STACK: 0, LOCAL: 0`, `2 CTAs/SM`.
template <uint32_t TILE_COLS>
__device__ __forceinline__ void nc_moe_w2_row_major_fallback(
    float* __restrict__ tmp,
    const __half* __restrict__ mid16,
    const uint8_t* __restrict__ slab,
    const ExpertSlabHeaderGpu* __restrict__ hdr,
    const uint32_t* __restrict__ exp_pairs,
    uint32_t np,
    uint32_t hidden,
    uint32_t inter
) {
    const uint8_t* w_base = slab + hdr->w2_weight_offset;
    const uint8_t* s_base = slab + hdr->w2_scale_offset;
    uint32_t wrow = inter >> 1;
    uint32_t srow = inter >> 5;
    uint32_t n_base = blockIdx.y * TILE_COLS;
    for (uint32_t off = threadIdx.x; off < TILE_COLS; off += blockDim.x) {
        uint32_t out_n = n_base + off;
        if (out_n >= hidden) continue;
        const uint8_t* wr = w_base + static_cast<size_t>(out_n) * wrow;
        const uint8_t* sr = s_base + static_cast<size_t>(out_n) * srow;
        for (uint32_t p = 0u; p < np; ++p) {
            uint32_t qr = __ldg(exp_pairs + p);
            const __half* mr = mid16 + static_cast<size_t>(qr) * inter;
            float acc = 0.0f;
            for (uint32_t b = 0u; b < srow; ++b) {
                float bs = decode_ue8m0(__ldg(sr + b));
                float dot = 0.0f;
                const uint32_t* wb = reinterpret_cast<const uint32_t*>(wr + (b << 4));
                #pragma unroll
                for (uint32_t w = 0u; w < 4u; ++w) {
                    float4 ev, od;
                    e2m1x8(__ldg(wb + w), ev, od);
                    uint32_t ko = (b << 5) + (w << 3);
                    dot = fmaf(ev.x, __half2float(__ldg(mr + ko + 0u)), fmaf(od.x, __half2float(__ldg(mr + ko + 1u)), dot));
                    dot = fmaf(ev.y, __half2float(__ldg(mr + ko + 2u)), fmaf(od.y, __half2float(__ldg(mr + ko + 3u)), dot));
                    dot = fmaf(ev.z, __half2float(__ldg(mr + ko + 4u)), fmaf(od.z, __half2float(__ldg(mr + ko + 5u)), dot));
                    dot = fmaf(ev.w, __half2float(__ldg(mr + ko + 6u)), fmaf(od.w, __half2float(__ldg(mr + ko + 7u)), dot));
                }
                acc = fmaf(dot, bs, acc);
            }
            tmp[static_cast<size_t>(qr) * hidden + out_n] = acc;
        }
    }
}

// 128B-coalesced `N_TILE = 256` (`grid.y = 3` for H=768), `r_step = 4`, 3+ CTAs/SM.
// Grid: (n_launch_work, ceil(hidden / 256), 1), Block: 256.
extern "C" __global__ __launch_bounds__(256, 3) void smalltide_nemochonk_moe_w2_mxfp4_grouped_bm256(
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
    (void)top_k;
    st_pdl_wait();
    uint32_t wi = blockIdx.x;
    uint32_t np = work[wi * 4u + 2u];
    if (np == 0u) return;
    uint32_t slot = work[wi * 4u + 0u];
    uint32_t exp_id = work[wi * 4u + 3u];
    const uint8_t* slab = nc_resolve_slab(pool, host_slabs, slab_stride, slot, exp_id);
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    uint32_t p0 = work[wi * 4u + 1u];
    if (hdr->_reserved[0] == 1u) {
        const uint16_t* bm_wi = (nz_bm16 != nullptr && np <= 16u && inter == 4096u)
            ? (nz_bm16 + static_cast<size_t>(wi) * 256u)
            : nullptr;
        nc_moe_w2_neuron_major_coalesced<256u>(tmp, mid16, slab, hdr, pairs + p0, np, hidden, inter, bm_wi);
        return;
    }
    nc_moe_w2_row_major_fallback<256u>(tmp, mid16, slab, hdr, pairs + p0, np, hidden, inter);
}

// 64B-coalesced `N_TILE = 128` (`grid.y = 6` for H=768), `r_step = 4`, 3+ CTAs/SM.
// Grid: (n_launch_work, ceil(hidden / 128), 1), Block: 256.
extern "C" __global__ __launch_bounds__(256, 3) void smalltide_nemochonk_moe_w2_mxfp4_grouped_bm128(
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
    (void)top_k;
    st_pdl_wait();
    uint32_t wi = blockIdx.x;
    uint32_t np = work[wi * 4u + 2u];
    if (np == 0u) return;
    uint32_t slot = work[wi * 4u + 0u];
    uint32_t exp_id = work[wi * 4u + 3u];
    const uint8_t* slab = nc_resolve_slab(pool, host_slabs, slab_stride, slot, exp_id);
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    uint32_t p0 = work[wi * 4u + 1u];
    if (hdr->_reserved[0] == 1u) {
        const uint16_t* bm_wi = (nz_bm16 != nullptr && np <= 16u && inter == 4096u)
            ? (nz_bm16 + static_cast<size_t>(wi) * 256u)
            : nullptr;
        nc_moe_w2_neuron_major_coalesced<128u>(tmp, mid16, slab, hdr, pairs + p0, np, hidden, inter, bm_wi);
        return;
    }
    nc_moe_w2_row_major_fallback<128u>(tmp, mid16, slab, hdr, pairs + p0, np, hidden, inter);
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
// Reduces `tmp[(r * top_k + k) * hidden + d] * renorm * w_k` (FP32 or BF16 tmp, FP32 accumulation)
// and applies 1-centered RMSNorm, writing FP32 or pre-quantized FP8 E4M3FN + per-row scale.
template <bool TMP_BF16, bool OUT_FP8>
__device__ __forceinline__ void nc_moe_reduce_norm_body(
    void* __restrict__ out_raw,
    float* __restrict__ out_fp8_scale,
    const void* __restrict__ tmp_raw,
    const uint32_t* __restrict__ route,
    const uint32_t* __restrict__ renorm_slot_table,
    const float* __restrict__ norm_w,
    uint32_t rows,
    uint32_t hidden,
    uint32_t top_k,
    float eps
) {
    using T = NcStreamTraits<TMP_BF16>;
    using Scalar = typename T::Scalar;
    using Vec4 = typename T::Vec4;

    uint32_t r = blockIdx.x;
    if (r >= rows || top_k > 32u) return;
    uint32_t tid = threadIdx.x;

    __shared__ float s_ew[32];
    __shared__ float s_w[8];
    __shared__ float s_max[8];

    bool aligned4 = ((hidden & 3u) == 0u)
        && ((reinterpret_cast<uintptr_t>(tmp_raw) & (sizeof(Vec4) - 1u)) == 0u)
        && ((reinterpret_cast<uintptr_t>(out_raw) & (OUT_FP8 ? 3u : 15u)) == 0u)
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

    const Scalar* tmp_r = reinterpret_cast<const Scalar*>(tmp_raw) + static_cast<size_t>(r) * top_k * hidden;

    if (aligned4 && hidden <= 3072u) {
        uint32_t h4 = hidden >> 2;
        const Vec4* t4 = reinterpret_cast<const Vec4*>(tmp_r);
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
                        float4 v = T::ldg4(t4, static_cast<uint32_t>(static_cast<size_t>(k) * h4 + i));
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
        if constexpr (OUT_FP8) {
            uint32_t* po_fp8 = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(out_raw) + static_cast<size_t>(r) * hidden);
            float amax = 0.0f;
            #pragma unroll
            for (uint32_t c = 0u; c < 3u; ++c) {
                uint32_t i = tid + c * 256u;
                if (i < h4) {
                    float4 wv = wreg[c];
                    float4 a = acc[c];
                    float4 y = make_float4(a.x * inv * wv.x, a.y * inv * wv.y, a.z * inv * wv.z, a.w * inv * wv.w);
                    acc[c] = y;
                    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w))));
                }
            }
            float row_max = nc_block256_max(amax, s_max);
            float scale = (row_max > 1e-12f) ? (row_max / 448.0f) : 1.0f;
            float inv_q = (row_max > 1e-12f) ? (448.0f / row_max) : 0.0f;
            if (tid == 0u) out_fp8_scale[r] = scale;
            #pragma unroll
            for (uint32_t c = 0u; c < 3u; ++c) {
                uint32_t i = tid + c * 256u;
                if (i < h4) {
                    po_fp8[i] = nc_pack_fp8x4_e4m3fn(acc[c], inv_q);
                }
            }
        } else {
            float4* o4 = reinterpret_cast<float4*>(reinterpret_cast<float*>(out_raw) + static_cast<size_t>(r) * hidden);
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
        }
        return;
    }

    if constexpr (OUT_FP8) {
        uint8_t* out_r = reinterpret_cast<uint8_t*>(out_raw) + static_cast<size_t>(r) * hidden;
        float sq = 0.0f;
        for (uint32_t d = tid; d < hidden; d += blockDim.x) {
            float acc = 0.0f;
            for (uint32_t k = 0u; k < top_k; ++k) {
                float wk = s_ew[k];
                if (wk != 0.0f) acc = fmaf(wk, T::load1(tmp_r, static_cast<uint32_t>(static_cast<size_t>(k) * hidden + d)), acc);
            }
            sq = fmaf(acc, acc, sq);
        }
        float inv = rsqrtf(nc_block256_sum(sq, s_w) / static_cast<float>(hidden) + eps);
        float amax = 0.0f;
        for (uint32_t d = tid; d < hidden; d += blockDim.x) {
            float acc = 0.0f;
            for (uint32_t k = 0u; k < top_k; ++k) {
                float wk = s_ew[k];
                if (wk != 0.0f) acc = fmaf(wk, T::load1(tmp_r, static_cast<uint32_t>(static_cast<size_t>(k) * hidden + d)), acc);
            }
            amax = fmaxf(amax, fabsf(acc * inv * norm_w[d]));
        }
        float row_max = nc_block256_max(amax, s_max);
        float scale = (row_max > 1e-12f) ? (row_max / 448.0f) : 1.0f;
        float inv_q = (row_max > 1e-12f) ? (448.0f / row_max) : 0.0f;
        if (tid == 0u) out_fp8_scale[r] = scale;
        for (uint32_t d = tid; d < hidden; d += blockDim.x) {
            float acc = 0.0f;
            for (uint32_t k = 0u; k < top_k; ++k) {
                float wk = s_ew[k];
                if (wk != 0.0f) acc = fmaf(wk, T::load1(tmp_r, static_cast<uint32_t>(static_cast<size_t>(k) * hidden + d)), acc);
            }
            out_r[d] = nc_pack_fp8x1_e4m3fn(acc * inv * norm_w[d], inv_q);
        }
    } else {
        float* out_r = reinterpret_cast<float*>(out_raw) + static_cast<size_t>(r) * hidden;
        float sq = 0.0f;
        for (uint32_t d = tid; d < hidden; d += blockDim.x) {
            float acc = 0.0f;
            for (uint32_t k = 0u; k < top_k; ++k) {
                float wk = s_ew[k];
                if (wk != 0.0f) acc = fmaf(wk, T::load1(tmp_r, static_cast<uint32_t>(static_cast<size_t>(k) * hidden + d)), acc);
            }
            out_r[d] = acc;
            sq = fmaf(acc, acc, sq);
        }
        float inv = rsqrtf(nc_block256_sum(sq, s_w) / static_cast<float>(hidden) + eps);
        for (uint32_t d = tid; d < hidden; d += blockDim.x) {
            out_r[d] = out_r[d] * inv * norm_w[d];
        }
    }
}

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
    nc_moe_reduce_norm_body<false, false>(out, nullptr, tmp, route, renorm_slot_table, norm_w, rows, hidden, top_k, eps);
}

extern "C" __global__ void smalltide_nemochonk_moe_reduce_norm_bf16tmp_f32(
    float* __restrict__ out,
    const uint16_t* __restrict__ tmp,
    const uint32_t* __restrict__ route,
    const uint32_t* __restrict__ renorm_slot_table,
    const float* __restrict__ norm_w,
    uint32_t rows,
    uint32_t hidden,
    uint32_t top_k,
    float eps
) {
    nc_moe_reduce_norm_body<true, false>(out, nullptr, tmp, route, renorm_slot_table, norm_w, rows, hidden, top_k, eps);
}

extern "C" __global__ void smalltide_nemochonk_moe_reduce_norm_f32tmp_fp8(
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_fp8_scale,
    const float* __restrict__ tmp,
    const uint32_t* __restrict__ route,
    const uint32_t* __restrict__ renorm_slot_table,
    const float* __restrict__ norm_w,
    uint32_t rows,
    uint32_t hidden,
    uint32_t top_k,
    float eps
) {
    nc_moe_reduce_norm_body<false, true>(out_fp8, out_fp8_scale, tmp, route, renorm_slot_table, norm_w, rows, hidden, top_k, eps);
}

extern "C" __global__ void smalltide_nemochonk_moe_reduce_norm_bf16tmp_fp8(
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_fp8_scale,
    const uint16_t* __restrict__ tmp,
    const uint32_t* __restrict__ route,
    const uint32_t* __restrict__ renorm_slot_table,
    const float* __restrict__ norm_w,
    uint32_t rows,
    uint32_t hidden,
    uint32_t top_k,
    float eps
) {
    nc_moe_reduce_norm_body<true, true>(out_fp8, out_fp8_scale, tmp, route, renorm_slot_table, norm_w, rows, hidden, top_k, eps);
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

__device__ __forceinline__ void nc_mma_m16n8k64_e2m1_e2m1(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sa, uint32_t sb
) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}

__device__ __forceinline__ void nc_ue8m0_from_bmax_mxf4(float bmax, uint8_t& sc_code, float& inv_sc) {
    if (bmax <= 1e-30f) {
        sc_code = 127u;
        inv_sc = 0.0f;
    } else {
        float need = bmax * (1.0f / 6.0f);
        uint32_t bits = __float_as_uint(need);
        uint32_t exp_u = (bits >> 23) & 0xFFu;
        if ((bits & 0x7FFFFFu) != 0u) exp_u += 1u;
        exp_u = min(max(exp_u, 1u), 254u);
        sc_code = static_cast<uint8_t>(exp_u);
        inv_sc = __uint_as_float((254u - exp_u) << 23);
    }
}

// Non-negative float -> 4-bit E2M1 magnitude code (0..7 for {0, 0.5, 1, 1.5, 2, 3, 4, 6}), RNE.
__device__ __forceinline__ uint32_t nc_f32_to_e2m1_pos(float a) {
    return static_cast<uint32_t>(a > 0.25f) + static_cast<uint32_t>(a >= 0.75f) + static_cast<uint32_t>(a > 1.25f)
         + static_cast<uint32_t>(a >= 1.75f) + static_cast<uint32_t>(a > 2.5f) + static_cast<uint32_t>(a >= 3.5f)
         + static_cast<uint32_t>(a > 5.0f);
}

__device__ __forceinline__ void nc_transpose_8x8_nibbles(
    uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3,
    uint32_t r4, uint32_t r5, uint32_t r6, uint32_t r7,
    uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3,
    uint32_t& o4, uint32_t& o5, uint32_t& o6, uint32_t& o7
) {
    uint32_t lo_p01_01 = __byte_perm(r0, r1, 0x5140u);
    uint32_t lo_p23_01 = __byte_perm(r2, r3, 0x5140u);
    uint32_t lo_u0 = __byte_perm(lo_p01_01, lo_p23_01, 0x5410u);
    uint32_t lo_u1 = __byte_perm(lo_p01_01, lo_p23_01, 0x7632u);
    uint32_t lo_p01_23 = __byte_perm(r0, r1, 0x7362u);
    uint32_t lo_p23_23 = __byte_perm(r2, r3, 0x7362u);
    uint32_t lo_u2 = __byte_perm(lo_p01_23, lo_p23_23, 0x5410u);
    uint32_t lo_u3 = __byte_perm(lo_p01_23, lo_p23_23, 0x7632u);

    uint32_t hi_p01_01 = __byte_perm(r4, r5, 0x5140u);
    uint32_t hi_p23_01 = __byte_perm(r6, r7, 0x5140u);
    uint32_t hi_u0 = __byte_perm(hi_p01_01, hi_p23_01, 0x5410u);
    uint32_t hi_u1 = __byte_perm(hi_p01_01, hi_p23_01, 0x7632u);
    uint32_t hi_p01_23 = __byte_perm(r4, r5, 0x7362u);
    uint32_t hi_p23_23 = __byte_perm(r6, r7, 0x7362u);
    uint32_t hi_u2 = __byte_perm(hi_p01_23, hi_p23_23, 0x5410u);
    uint32_t hi_u3 = __byte_perm(hi_p01_23, hi_p23_23, 0x7632u);

    auto pack_pair = [](uint32_t u_lo, uint32_t u_hi, uint32_t& even_out, uint32_t& odd_out) {
        uint32_t el = (u_lo & 0x000F000Fu) | ((u_lo & 0x0F000F00u) >> 4);
        uint32_t eh = (u_hi & 0x000F000Fu) | ((u_hi & 0x0F000F00u) >> 4);
        even_out = __byte_perm(el, eh, 0x6420u);
        uint32_t ol = ((u_lo & 0x00F000F0u) >> 4) | ((u_lo & 0xF000F000u) >> 8);
        uint32_t oh = ((u_hi & 0x00F000F0u) >> 4) | ((u_hi & 0xF000F000u) >> 8);
        odd_out = __byte_perm(ol, oh, 0x6420u);
    };
    pack_pair(lo_u0, hi_u0, o0, o1);
    pack_pair(lo_u1, hi_u1, o2, o3);
    pack_pair(lo_u2, hi_u2, o4, o5);
    pack_pair(lo_u3, hi_u3, o6, o7);
}

__device__ __forceinline__ uint8_t nc_f32_to_e4m3_byte(float v) {
    uint16_t packed;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(packed) : "f"(v), "f"(0.0f));
    return static_cast<uint8_t>(packed & 0xFFu);
}

// Fused `p64`/`p128` grouping + `z_in (f32) -> MXFP8 (x8 + x_sc)` inside existing `xscratch` buffer (+0 B VRAM!).
// Grid: `(1 + extra_blocks, 1, 1)`, Block: 512 (16 warps; each warp quantizes 32-elem MXFP8 blocks).
template <uint32_t MAX_P>
__device__ __forceinline__ void nc_moe_group_512_mxf8_body(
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
    uint32_t nw = (c + (MAX_P - 1u)) / MAX_P;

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

extern "C" __global__ __launch_bounds__(512) void smalltide_nemochonk_moe_group_512_p64_mxf8(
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
    nc_moe_group_512_mxf8_body<64u>(desc, route, slot_table, x_buf, z_in, rows, hidden, top_k, pairs_off_u32, max_work, n_launch_work);
}

extern "C" __global__ __launch_bounds__(512) void smalltide_nemochonk_moe_group_512_p128_mxf8(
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
    nc_moe_group_512_mxf8_body<128u>(desc, route, slot_table, x_buf, z_in, rows, hidden, top_k, pairs_off_u32, max_work, n_launch_work);
}

// Shared SMEM for Blackwell `sm_120a` MXFP4 x MXFP8 prefill W1 (`MAX_P=64`: 17.75 KiB, `MAX_P=128`: 34.3 KiB).
template <uint32_t MAX_P>
struct NcMoeW1Mxf8Smem {
    uint32_t xrow[MAX_P];            // 256 B (64) or 512 B (128)
    union {
        struct {
            uint4    x8[2][MAX_P][8]; // 16 KiB (64) or 32 KiB (128), XOR-swizzled `c ^ (r & 7)`
            uint32_t xsc[2][MAX_P];   // 512 B (64) or 1024 B (128)
        } k;
        struct {
            float    out[4][16][36];          //  9,216 B (stride 36 = 0 bank conflicts!)
            uint32_t mid4[MAX_P / 16u][16][16]; // 4,096 B (64) or 8,192 B (128)
            uint8_t  sc[MAX_P / 16u][16][4];  //    256 B (64) or   512 B (128)
        } ep;                                 // 13,568 B <= 16,896 B (64); 17,920 B <= 33,792 B (128)
    } u;
};

// Blackwell `sm_120a` Native `kind::mxf8f6f4` 64/128-pair Shared-Input Prefill MXFP4 W1 (`np <= MAX_P`):
// - `MAX_P == 64` keeps `(n_launch_work, ceil(inter / 128), 1)` (GB10 24 MB L2: `-35.7 ms` vs flipped!).
// - `MAX_P == 128` uses flipped `(ceil(inter / 128), n_launch_work, 1)` for wide RTX PRO 6000 L2.
// - Double-buffered XOR-swizzled SMEM staging (`ZERO` global `x8` loads in inner loop!).
// - 64B full-sector `__ldg(uint4*)` 1-ahead pipelined `W1` loads + exact 4-shuffle 4x4 in-register transpose.
template <bool MID4, uint32_t MAX_P>
__device__ __forceinline__ void nc_moe_w1_mxfp4_mxf8_impl(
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
    constexpr uint32_t PT_MAX = MAX_P / 16u;
    uint32_t wi = (MAX_P == 64u) ? blockIdx.x : blockIdx.y;
    uint32_t np = work[wi * 4u + 2u];
    if (np == 0u) return;
    uint32_t slot = work[wi * 4u + 0u];
    uint32_t p0 = work[wi * 4u + 1u];

    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;

    __shared__ NcMoeW1Mxf8Smem<MAX_P> smem;
    if (tid < np) {
        smem.xrow[tid] = __ldg(pairs + p0 + tid) / top_k;
    }
    __syncthreads();

    uint32_t n0_cta = ((MAX_P == 64u) ? blockIdx.y : blockIdx.x) * 128u;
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

    MmaTile16x16 c[PT_MAX];
    #pragma unroll
    for (uint32_t pt = 0u; pt < PT_MAX; ++pt) c[pt] = mma_zero();

    uint32_t n_blk = K >> 5;
    uint32_t n_blk4 = n_blk & ~3u;
    bool xsc_u32_ok = ((srow & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(x_sc) & 3u) == 0u);
    uint32_t ld_r0 = tid >> 3;
    uint32_t ld_c = tid & 7u;

    auto load_x_chunk4 = [&](uint32_t buf, uint32_t b0) {
        size_t col_off = static_cast<size_t>(b0) << 5;
        #pragma unroll
        for (uint32_t rb = 0u; rb < MAX_P; rb += 32u) {
            uint32_t lr = ld_r0 + rb;
            if (lr < np) {
                uint32_t xr = smem.xrow[lr];
                smem.u.k.x8[buf][lr][ld_c ^ (lr & 7u)] =
                    __ldg(reinterpret_cast<const uint4*>(x8 + static_cast<size_t>(xr) * K + col_off) + ld_c);
            }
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
        for (uint32_t pt = 0u; pt < PT_MAX; ++pt) {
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
            for (uint32_t pt = 0u; pt < PT_MAX; ++pt) {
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

    // Epilogue: stage ClampedReLU^2 into `smem.u.out[wp][16][32]` and quantize 32-col MXFP8/MXFP4 blocks!
    uint32_t wp = wid >> 1;          // 0..3 (which 32-col block of the 128-col CTA)
    uint32_t sub_w = wid & 1u;       // 0 or 1 (which 16-col half within the 32-col block)
    uint32_t c_off = sub_w * 16u;
    uint32_t cm0 = t4 * 2u, cm1 = cm0 + 1u, cm2 = 8u + cm0, cm3 = cm2 + 1u;
    uint32_t n_blk_col = n0_cta + wp * 32u;
    uint32_t n_sc_stride = N >> 5;
    uint32_t sc_col = n_blk_col >> 5;

    #pragma unroll
    for (uint32_t pt = 0u; pt < PT_MAX; ++pt) {
        uint32_t p_base = pt * 16u;
        if (p_base >= np) break;
        uint32_t m_cnt = min(16u, np - p_base);
        smem.u.ep.out[wp][cm0][c_off + g]      = nc_clamped_relu2(c[pt].v[0], 16.0f);
        smem.u.ep.out[wp][cm1][c_off + g]      = nc_clamped_relu2(c[pt].v[1], 16.0f);
        smem.u.ep.out[wp][cm0][c_off + g + 8u] = nc_clamped_relu2(c[pt].v[2], 16.0f);
        smem.u.ep.out[wp][cm1][c_off + g + 8u] = nc_clamped_relu2(c[pt].v[3], 16.0f);
        smem.u.ep.out[wp][cm2][c_off + g]      = nc_clamped_relu2(c[pt].v[4], 16.0f);
        smem.u.ep.out[wp][cm3][c_off + g]      = nc_clamped_relu2(c[pt].v[5], 16.0f);
        smem.u.ep.out[wp][cm2][c_off + g + 8u] = nc_clamped_relu2(c[pt].v[6], 16.0f);
        smem.u.ep.out[wp][cm3][c_off + g + 8u] = nc_clamped_relu2(c[pt].v[7], 16.0f);
        __syncthreads();

        if constexpr (MID4) {
            if (n_blk_col < N) {
                for (uint32_t mr = sub_w; mr < m_cnt; mr += 2u) {
                    float v = smem.u.ep.out[wp][mr][lane];
                    float bmax = v; // ClampedReLU^2 >= 0!
                    #pragma unroll
                    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                        bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, off));
                    }
                    uint8_t sc_code;
                    float inv_sc;
                    nc_ue8m0_from_bmax_mxf4(bmax, sc_code, inv_sc);
                    uint32_t k = nc_f32_to_e2m1_pos(v * inv_sc);
                    uint32_t p2 = k  | (__shfl_down_sync(0xFFFFFFFFu, k,  1u) << 4);
                    uint32_t p4 = p2 | (__shfl_down_sync(0xFFFFFFFFu, p2, 2u) << 8);
                    uint32_t p8 = p4 | (__shfl_down_sync(0xFFFFFFFFu, p4, 4u) << 16);
                    if ((lane & 7u) == 0u) {
                        smem.u.ep.mid4[pt][mr][wp * 4u + (lane >> 3)] = p8;
                    }
                    if (lane == 0u) {
                        smem.u.ep.sc[pt][mr][wp] = sc_code;
                    }
                }
            }
            if (pt + 1u < PT_MAX && p_base + 16u < np) {
                __syncthreads();
            }
        } else {
            if (n_blk_col < N) {
                for (uint32_t mr = sub_w; mr < m_cnt; mr += 2u) {
                    float v = smem.u.ep.out[wp][mr][lane];
                    float bmax = v; // ClampedReLU^2 >= 0!
                    #pragma unroll
                    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                        bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, off));
                    }
                    uint32_t dst_row = p0 + p_base + mr;
                    uint8_t sc_code;
                    float inv_sc;
                    nc_ue8m0_from_bmax(bmax, sc_code, inv_sc);
                    mid8[static_cast<size_t>(dst_row) * N + n_blk_col + lane] = nc_f32_to_e4m3_byte(v * inv_sc);
                    if (lane == 0u) {
                        mid_sc[static_cast<size_t>(dst_row) * n_sc_stride + sc_col] = sc_code;
                    }
                }
            }
            if (pt + 1u < PT_MAX && p_base + 16u < np) {
                __syncthreads();
            }
        }
    }

    if constexpr (MID4) {
        __syncthreads();
        uint32_t wr0 = tid >> 4;
        uint32_t wc = tid & 15u;
        if (n0_cta + wc * 8u < N) {
            for (uint32_t r = wr0; r < np; r += 16u) {
                uint32_t dst_row = p0 + r;
                uint32_t* dst_p = reinterpret_cast<uint32_t*>(
                    mid8 + static_cast<size_t>(dst_row) * (N >> 1) + (n0_cta >> 1)) + wc;
                uint32_t val = smem.u.ep.mid4[r >> 4][r & 15u][wc];
                asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(dst_p), "r"(val) : "memory");
            }
        }
        if (tid < np) {
            uint32_t dst_row = p0 + tid;
            uint32_t sc_base = n0_cta >> 5;
            uint8_t* sc_ptr = mid_sc + static_cast<size_t>(dst_row) * n_sc_stride + sc_base;
            if (n0_cta + 128u <= N && ((reinterpret_cast<uintptr_t>(sc_ptr) & 3u) == 0u)) {
                *reinterpret_cast<uint32_t*>(sc_ptr) = *reinterpret_cast<const uint32_t*>(&smem.u.ep.sc[tid >> 4][tid & 15u][0]);
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    if (n0_cta + j * 32u < N) {
                        sc_ptr[j] = smem.u.ep.sc[tid >> 4][tid & 15u][j];
                    }
                }
            }
        }
    }
}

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
    nc_moe_w1_mxfp4_mxf8_impl<false, 64u>(mid_buf, x_buf, pool, work, pairs, slab_stride, x_sc_off, mid_sc_off, K, N, top_k);
}

// Wave 10I: W4A8 W1 writing MXFP4 `mid4 + mid_sc` (half the DRAM traffic vs `mid8`!).
extern "C" __global__ __launch_bounds__(256, 3) void smalltide_nemochonk_moe_w1_mxfp4_p64_mxf8_mid4(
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
    nc_moe_w1_mxfp4_mxf8_impl<true, 64u>(mid_buf, x_buf, pool, work, pairs, slab_stride, x_sc_off, mid_sc_off, K, N, top_k);
}

// Wave 19A: L2-Coherent `p128` W1 (`grid = (ceil(inter / 128), n_launch_work, 1)`, `__launch_bounds__(256, 2)`).
extern "C" __global__ __launch_bounds__(256, 2) void smalltide_nemochonk_moe_w1_mxfp4_p128_mxf8(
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
    nc_moe_w1_mxfp4_mxf8_impl<false, 128u>(mid_buf, x_buf, pool, work, pairs, slab_stride, x_sc_off, mid_sc_off, K, N, top_k);
}

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_nemochonk_moe_w1_mxfp4_p128_mxf8_mid4(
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
    nc_moe_w1_mxfp4_mxf8_impl<true, 128u>(mid_buf, x_buf, pool, work, pairs, slab_stride, x_sc_off, mid_sc_off, K, N, top_k);
}

// Double-buffered SMEM for Blackwell `sm_120a`/`sm_121a` MXFP4 x MXFP8 prefill W2
// (`23.4 KiB` total = 2 CTAs/SM, 0 bank conflicts, HALF the `__syncthreads()` barriers!).
struct NcMoeW2Mxf8Stage {
    uint32_t mid8[64][12];    // 3,072 B (16B aligned, stride 12 words = 0 bank conflicts!)
    uint8_t  mid_sc[64];      //    64 B
    uint8_t  s2[256];         //   256 B
    uint32_t w2_t[8][264];    // 8,448 B (swizzled `col ^ ((col >> 5) & 7)` = 0 bank conflicts on store & load!)
};

struct NcMoeW2Mxf8Smem {
    uint32_t pairs[64];            //    256 B
    NcMoeW2Mxf8Stage stage[2];     // 23,680 B
};

__device__ __forceinline__ uint32_t nc_w2_swz(uint32_t col) {
    return col ^ ((col >> 5) & 7u);
}

// Blackwell `sm_120a`/`sm_121a` Native `kind::mxf8f6f4` `v1` neuron-major W2 (`1 <= np <= 64`, `N_TILE = 256`, `Block = 256`):
// - Grid is `(ceil(hidden/256), n_work, 1)` so all 3 col-tiles for the same work item run together
//   -> 100% L2 hit on `mid8` (256 KB/work-item) AND `W2` even on 24 MB L2 (DGX Spark GB10)!
// - Double-buffered SMEM cuts `__syncthreads()` in half (128 instead of 256 barriers per CTA).
// - `w2` loaded as 128B full-line `st_ld_noalloc_u32` (32 threads x 4B per K-row), transposed in-register
//   into bank-conflict-free `w2_t[8][264]`, overlapped 1-ahead with `m16n8k32` MMAs!
// - Zero `t0/t1` temp accumulators, zero `decode_ue8m0`, zero `fmaf` scaling, coalesced `float4` epilogue!
template <bool TMP_BF16>
__device__ __forceinline__ void nc_moe_w2_neuron_major_mxf8_p64(
    void* __restrict__ tmp_raw,
    const uint8_t* __restrict__ mid8,
    const uint8_t* __restrict__ mid_sc,
    const uint8_t* __restrict__ slab,
    const ExpertSlabHeaderGpu* __restrict__ hdr,
    const uint32_t* __restrict__ exp_pairs,
    uint32_t tile_col0,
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

    const uint8_t* w2_base = slab + hdr->w2_weight_offset;
    const uint8_t* s2_base = slab + hdr->w2_scale_offset;
    const size_t w2_k_stride = static_cast<size_t>(hidden >> 1);
    const size_t s2_g_stride = static_cast<size_t>(hidden);
    const size_t sc_row_stride = static_cast<size_t>(inter >> 5);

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

    auto store_stage = [&](uint32_t buf, uint4 mid_v, uint8_t msc_v, uint8_t s2_v,
                           uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
        NcMoeW2Mxf8Stage& st = smem.stage[buf];
        if (tid < 128u) {
            *reinterpret_cast<uint4*>(&st.mid8[p_loc][k16 * 4u]) = mid_v;
        }
        if (tid < 64u) st.mid_sc[tid] = msc_v;
        st.s2[tid] = s2_v;

        // In-register 4x8 transpose + nibble << 2 unpack straight into bank-conflict-free `st.w2_t[k_grp][swz]`!
        uint32_t p01_01 = __byte_perm(r0, r1, 0x5140u);
        uint32_t p23_01 = __byte_perm(r2, r3, 0x5140u);
        uint32_t u0 = __byte_perm(p01_01, p23_01, 0x5410u);
        uint32_t u1 = __byte_perm(p01_01, p23_01, 0x7632u);
        uint32_t p01_23 = __byte_perm(r0, r1, 0x7362u);
        uint32_t p23_23 = __byte_perm(r2, r3, 0x7362u);
        uint32_t u2 = __byte_perm(p01_23, p23_23, 0x5410u);
        uint32_t u3 = __byte_perm(p01_23, p23_23, 0x7632u);

        uint32_t cb = c8 * 8u;
        st.w2_t[k_grp][nc_w2_swz(cb + 0u)] = (u0 & 0x0F0F0F0Fu) << 2;
        st.w2_t[k_grp][nc_w2_swz(cb + 1u)] = (u0 & 0xF0F0F0F0u) >> 2;
        st.w2_t[k_grp][nc_w2_swz(cb + 2u)] = (u1 & 0x0F0F0F0Fu) << 2;
        st.w2_t[k_grp][nc_w2_swz(cb + 3u)] = (u1 & 0xF0F0F0F0u) >> 2;
        st.w2_t[k_grp][nc_w2_swz(cb + 4u)] = (u2 & 0x0F0F0F0Fu) << 2;
        st.w2_t[k_grp][nc_w2_swz(cb + 5u)] = (u2 & 0xF0F0F0F0u) >> 2;
        st.w2_t[k_grp][nc_w2_swz(cb + 6u)] = (u3 & 0x0F0F0F0Fu) << 2;
        st.w2_t[k_grp][nc_w2_swz(cb + 7u)] = (u3 & 0xF0F0F0F0u) >> 2;
    };

    const uint32_t n_blk = inter >> 5;
    if (n_blk > 0u) {
        uint4 mid_v = mid_ok ? __ldg(reinterpret_cast<const uint4*>(mid_ptr)) : make_uint4(0u, 0u, 0u, 0u);
        uint8_t msc_v = msc_ok ? __ldg(msc_ptr) : 127u;
        uint8_t s2_v = s2_ok ? __ldg(s2_base + tile_col0 + tid) : 127u;
        uint32_t r0, r1, r2, r3;
        load_w2_4(0u, r0, r1, r2, r3);
        store_stage(0u, mid_v, msc_v, s2_v, r0, r1, r2, r3);
        __syncthreads(); // Stage 0 + `smem.pairs` ready!

        for (uint32_t gb = 0u; gb < n_blk; ++gb) {
            const uint32_t cur = gb & 1u;
            const uint32_t gbn = gb + 1u;
            uint4 mid_nxt = make_uint4(0u, 0u, 0u, 0u);
            uint8_t msc_nxt = 127u;
            uint8_t s2_nxt = 127u;
            uint32_t r0n = 0u, r1n = 0u, r2n = 0u, r3n = 0u;
            if (gbn < n_blk) {
                if (mid_ok) mid_nxt = st_ld_l2_evict_u4(reinterpret_cast<const uint4*>(mid_ptr + (gbn << 5)));
                if (msc_ok) msc_nxt = __ldg(msc_ptr + gbn);
                if (s2_ok) s2_nxt = __ldg(s2_base + static_cast<size_t>(gbn) * s2_g_stride + tile_col0 + tid);
                load_w2_4(gbn, r0n, r1n, r2n, r3n);
            }

            const NcMoeW2Mxf8Stage& st = smem.stage[cur];
            // Preload `mid8` B-fragments once and reuse across all `ct` col-tiles!
            uint32_t b00 = st.mid8[p_base + g][t4];
            uint32_t b01 = st.mid8[p_base + g][4u + t4];
            uint32_t sb0 = static_cast<uint32_t>(st.mid_sc[p_base + g]);
            uint32_t b10 = 0u, b11 = 0u, sb1 = 127u;
            if (has_hi0) {
                b10 = st.mid8[p_base + 8u + g][t4];
                b11 = st.mid8[p_base + 8u + g][4u + t4];
                sb1 = static_cast<uint32_t>(st.mid_sc[p_base + 8u + g]);
            }
            uint32_t b20 = 0u, b21 = 0u, sb2 = 127u;
            uint32_t b30 = 0u, b31 = 0u, sb3 = 127u;
            if (has_p1) {
                b20 = st.mid8[p_base + 16u + g][t4];
                b21 = st.mid8[p_base + 16u + g][4u + t4];
                sb2 = static_cast<uint32_t>(st.mid_sc[p_base + 16u + g]);
                if (has_hi1) {
                    b30 = st.mid8[p_base + 24u + g][t4];
                    b31 = st.mid8[p_base + 24u + g][4u + t4];
                    sb3 = static_cast<uint32_t>(st.mid_sc[p_base + 24u + g]);
                }
            }

            #pragma unroll
            for (uint32_t ct = 0u; ct < 4u; ++ct) {
                if (ct >= n_ct) break;
                uint32_t col_w = warp_col_base + ct * 16u;
                if (tile_col0 + col_w >= hidden) continue;
                uint32_t sl_c = nc_w2_swz(col_w + g);
                uint32_t sh_c = nc_w2_swz(col_w + 8u + g);
                uint32_t a0 = st.w2_t[t4][sl_c];
                uint32_t a2 = st.w2_t[4u + t4][sl_c];
                uint32_t a1 = st.w2_t[t4][sh_c];
                uint32_t a3 = st.w2_t[4u + t4][sh_c];
                uint32_t sa = (t4 == 0u) ? static_cast<uint32_t>(st.s2[col_w + g]) : static_cast<uint32_t>(st.s2[col_w + 8u + g]);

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

            if (gbn < n_blk) {
                store_stage(cur ^ 1u, mid_nxt, msc_nxt, s2_nxt, r0n, r1n, r2n, r3n);
                __syncthreads(); // Only ONE barrier per K-block!
            }
        }
        __syncthreads(); // Ensure all warps finish reading `stage[cur]` before epilogue reuses `stage[0].w2_t`.
    } else {
        __syncthreads();
    }

    // Coalesced float4 epilogue staged through `smem.stage[0].w2_t` (`8,448 B >= 8*16*16*4 = 8,192 B`, 0 extra SMEM!).
    float (*s_out)[16][16] = reinterpret_cast<float (*)[16][16]>(&smem.stage[0].w2_t[0][0]);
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
                size_t dst_off = static_cast<size_t>(smem.pairs[p_off_local + mr]) * hidden + dst_col;
                float4 v = *reinterpret_cast<const float4*>(&s_out[wid][mr][c4]);
                if constexpr (TMP_BF16) {
                    st_st_cs_u2(reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(tmp_raw) + dst_off),
                                make_uint2(pack_bf16x2_rne(v.x, v.y), pack_bf16x2_rne(v.z, v.w)));
                } else {
                    st_st_cs_f4(reinterpret_cast<float4*>(reinterpret_cast<float*>(tmp_raw) + dst_off), v);
                }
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
template <bool TMP_BF16>
__device__ __forceinline__ void nc_moe_w2_row_major_mxf8_p64(
    void* __restrict__ tmp_raw,
    const uint8_t* __restrict__ mid8,
    const uint8_t* __restrict__ mid_sc,
    const uint8_t* __restrict__ slab,
    const ExpertSlabHeaderGpu* __restrict__ hdr,
    const uint32_t* __restrict__ exp_pairs,
    uint32_t tile_col0,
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
        auto store_tmp = [&](uint32_t pair_idx, uint32_t col, float val) {
            size_t off = static_cast<size_t>(pair_idx) * hidden + col;
            if constexpr (TMP_BF16) {
                reinterpret_cast<uint16_t*>(tmp_raw)[off] = f32_to_bf16_rne(val);
            } else {
                reinterpret_cast<float*>(tmp_raw)[off] = val;
            }
        };
        #pragma unroll
        for (uint32_t pt = 0u; pt < 4u; ++pt) {
            uint32_t p_base = pt * 16u;
            if (p_base >= np) break;
            if (blo) {
                if (p_base + cm0 < np) store_tmp(smem.pairs[p_base + cm0], nl, c[pt].v[0]);
                if (p_base + cm1 < np) store_tmp(smem.pairs[p_base + cm1], nl, c[pt].v[1]);
                if (p_base + cm2 < np) store_tmp(smem.pairs[p_base + cm2], nl, c[pt].v[4]);
                if (p_base + cm3 < np) store_tmp(smem.pairs[p_base + cm3], nl, c[pt].v[5]);
            }
            if (bhi) {
                if (p_base + cm0 < np) store_tmp(smem.pairs[p_base + cm0], nh, c[pt].v[2]);
                if (p_base + cm1 < np) store_tmp(smem.pairs[p_base + cm1], nh, c[pt].v[3]);
                if (p_base + cm2 < np) store_tmp(smem.pairs[p_base + cm2], nh, c[pt].v[6]);
                if (p_base + cm3 < np) store_tmp(smem.pairs[p_base + cm3], nh, c[pt].v[7]);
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
    uint32_t wi = blockIdx.y;
    uint32_t tile_col0 = blockIdx.x * 256u;
    uint32_t np = work[wi * 4u + 2u];
    if (np == 0u) return;
    uint32_t slot = work[wi * 4u + 0u];
    uint32_t p0 = work[wi * 4u + 1u];
    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint8_t* mid8 = mid_buf;
    const uint8_t* mid_sc = mid_buf + mid_sc_off;
    if (hdr->_reserved[0] == 1u) {
        nc_moe_w2_neuron_major_mxf8_p64<false>(tmp, mid8, mid_sc, slab, hdr, pairs + p0, tile_col0, p0, np, hidden, inter, mxf_smem);
    } else {
        nc_moe_w2_row_major_mxf8_p64<false>(tmp, mid8, mid_sc, slab, hdr, pairs + p0, tile_col0, p0, np, hidden, inter, mxf_smem);
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_nemochonk_moe_w2_mxfp4_p64_mxf8_bf16tmp(
    uint16_t* __restrict__ tmp,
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
    uint32_t wi = blockIdx.y;
    uint32_t tile_col0 = blockIdx.x * 256u;
    uint32_t np = work[wi * 4u + 2u];
    if (np == 0u) return;
    uint32_t slot = work[wi * 4u + 0u];
    uint32_t p0 = work[wi * 4u + 1u];
    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint8_t* mid8 = mid_buf;
    const uint8_t* mid_sc = mid_buf + mid_sc_off;
    if (hdr->_reserved[0] == 1u) {
        nc_moe_w2_neuron_major_mxf8_p64<true>(tmp, mid8, mid_sc, slab, hdr, pairs + p0, tile_col0, p0, np, hidden, inter, mxf_smem);
    } else {
        nc_moe_w2_row_major_mxf8_p64<true>(tmp, mid8, mid_sc, slab, hdr, pairs + p0, tile_col0, p0, np, hidden, inter, mxf_smem);
    }
}

// ============================================================================
// Wave 10I: Blackwell (`sm_120a` / `sm_121a`) Native `kind::mxf4` W4A4 Prefill W2
// (`m16n8k64`, `K = 64` stages, 64 `__syncthreads()`, direct 4-bit nibble pack,
//  `N_TILE = 256` -> 24 KiB SMEM or `N_TILE = 384` -> 32.5 KiB SMEM!).
// ============================================================================
template <int N_TILE>
struct NcMoeW2Mxf4Stage {
    uint32_t mid4[64][12];           // 3,072 B (16B aligned, stride 12 = 0 bank conflicts!)
    uint16_t mid_sc[64];             //   128 B (2 ue8m0 bytes per pair per K=64 stage)
    uint16_t s2[N_TILE];             //   512 B (N=256) or 768 B (N=384)
    uint32_t w2_t[8][N_TILE + 8];    // 8,448 B (N=256) or 12,544 B (N=384), 0 bank conflicts!
};

template <int N_TILE>
struct NcMoeW2Mxf4Smem {
    uint32_t pairs[64];              //   256 B
    NcMoeW2Mxf4Stage<N_TILE> stage[2];
};

template <int N_TILE, bool TMP_BF16>
__device__ __forceinline__ void nc_moe_w2_neuron_major_mxf4_p64(
    void* __restrict__ tmp_raw,
    const uint8_t* __restrict__ mid4,
    const uint8_t* __restrict__ mid_sc,
    const uint8_t* __restrict__ slab,
    const ExpertSlabHeaderGpu* __restrict__ hdr,
    const uint32_t* __restrict__ exp_pairs,
    uint32_t tile_col0,
    uint32_t p0,
    uint32_t np,
    uint32_t hidden,
    uint32_t inter,
    NcMoeW2Mxf4Smem<N_TILE>& smem
) {
    static_assert(N_TILE == 256 || N_TILE == 384, "N_TILE must be 256 or 384");
    constexpr uint32_t MAX_CT = (N_TILE == 384) ? 6u : 4u;

    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t g = lane >> 2;
    uint32_t t4 = lane & 3u;

    if (tid < np) smem.pairs[tid] = __ldg(exp_pairs + tid);

    const uint8_t* w2_base = slab + hdr->w2_weight_offset;
    const uint8_t* s2_base = slab + hdr->w2_scale_offset;
    const size_t w2_k_stride = static_cast<size_t>(hidden >> 1);
    const size_t s2_g_stride = static_cast<size_t>(hidden);
    const size_t mid4_row_stride = static_cast<size_t>(inter >> 1);
    const size_t sc_row_stride = static_cast<size_t>(inter >> 5);

    // 256 threads = 8 k-groups (8 K-rows each = 64 K-rows) x 32 col-groups (8 cols each = 256 cols/pass).
    const uint32_t k_grp = wid;        // 0..7 -> K-rows [k_grp*8 .. k_grp*8+7]
    const uint32_t c8_0 = lane;        // 0..31 -> cols [c8_0*8 .. c8_0*8+7]
    const bool c8_0_ok = (tile_col0 + c8_0 * 8u) < hidden;
    const size_t w2_c0_off = static_cast<size_t>((tile_col0 + c8_0 * 8u) >> 1);

    const uint32_t c8_1 = 32u + lane;  // 32..47 (only used when N_TILE == 384 && lane < 16)
    const bool c8_1_ok = (N_TILE == 384) && (lane < 16u) && ((tile_col0 + c8_1 * 8u) < hidden);
    const size_t w2_c1_off = static_cast<size_t>((tile_col0 + c8_1 * 8u) >> 1);

    const bool s2_0_ok = (tile_col0 + tid) < hidden;
    const bool s2_1_ok = (N_TILE == 384) && (tid < 128u) && ((tile_col0 + 256u + tid) < hidden);

    // `tid < 128`: loads `mid4[0..np-1]` (64 pairs x 32 bytes = 2048 B = 128 x uint4!).
    const uint32_t p_loc = tid >> 1;   // 0..63
    const uint32_t k16 = tid & 1u;     // 0 or 1 -> 16 bytes = 4 uint32s
    const bool mid_ok = (tid < 128u && p_loc < np);
    const uint8_t* mid_ptr = mid_ok ? (mid4 + static_cast<size_t>(p0 + p_loc) * mid4_row_stride + k16 * 16u) : nullptr;
    const bool msc_ok = (tid < np);
    const uint8_t* msc_ptr = msc_ok ? (mid_sc + static_cast<size_t>(p0 + tid) * sc_row_stride) : nullptr;

    const bool big_np = (np > 32u);
    const uint32_t half_id = big_np ? (wid >> 2) : 0u;
    const uint32_t cg = big_np ? (wid & 3u) : wid;
    const uint32_t warp_col_base = big_np ? (cg * (N_TILE / 4)) : (cg * (N_TILE / 8));
    const uint32_t n_ct = big_np ? MAX_CT : (MAX_CT / 2u);
    const uint32_t p_base = half_id * 32u;
    const uint32_t m_cnt = big_np ? ((half_id == 0u) ? 32u : (np - 32u)) : np;
    const bool has_hi0 = (m_cnt > 8u);
    const bool has_p1 = (m_cnt > 16u);
    const bool has_hi1 = (m_cnt > 24u);

    MmaTile16x16 c0[MAX_CT], c1[MAX_CT];
    #pragma unroll
    for (uint32_t ct = 0u; ct < MAX_CT; ++ct) {
        c0[ct] = mma_zero();
        c1[ct] = mma_zero();
    }

    auto load_w2_8 = [&](uint32_t gb, bool ok, size_t c_off,
                         uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                         uint32_t& r4, uint32_t& r5, uint32_t& r6, uint32_t& r7) {
        if (ok) {
            size_t k0 = static_cast<size_t>((gb << 6) + k_grp * 8u);
            r0 = st_ld_noalloc_u32(reinterpret_cast<const uint32_t*>(w2_base + (k0 + 0u) * w2_k_stride + c_off));
            r1 = st_ld_noalloc_u32(reinterpret_cast<const uint32_t*>(w2_base + (k0 + 1u) * w2_k_stride + c_off));
            r2 = st_ld_noalloc_u32(reinterpret_cast<const uint32_t*>(w2_base + (k0 + 2u) * w2_k_stride + c_off));
            r3 = st_ld_noalloc_u32(reinterpret_cast<const uint32_t*>(w2_base + (k0 + 3u) * w2_k_stride + c_off));
            r4 = st_ld_noalloc_u32(reinterpret_cast<const uint32_t*>(w2_base + (k0 + 4u) * w2_k_stride + c_off));
            r5 = st_ld_noalloc_u32(reinterpret_cast<const uint32_t*>(w2_base + (k0 + 5u) * w2_k_stride + c_off));
            r6 = st_ld_noalloc_u32(reinterpret_cast<const uint32_t*>(w2_base + (k0 + 6u) * w2_k_stride + c_off));
            r7 = st_ld_noalloc_u32(reinterpret_cast<const uint32_t*>(w2_base + (k0 + 7u) * w2_k_stride + c_off));
        } else {
            r0 = r1 = r2 = r3 = r4 = r5 = r6 = r7 = 0u;
        }
    };

    auto store_w2_8 = [&](NcMoeW2Mxf4Stage<N_TILE>& st, uint32_t cb,
                          uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3,
                          uint32_t r4, uint32_t r5, uint32_t r6, uint32_t r7) {
        uint32_t o0, o1, o2, o3, o4, o5, o6, o7;
        nc_transpose_8x8_nibbles(r0, r1, r2, r3, r4, r5, r6, r7, o0, o1, o2, o3, o4, o5, o6, o7);
        st.w2_t[k_grp][nc_w2_swz(cb + 0u)] = o0;
        st.w2_t[k_grp][nc_w2_swz(cb + 1u)] = o1;
        st.w2_t[k_grp][nc_w2_swz(cb + 2u)] = o2;
        st.w2_t[k_grp][nc_w2_swz(cb + 3u)] = o3;
        st.w2_t[k_grp][nc_w2_swz(cb + 4u)] = o4;
        st.w2_t[k_grp][nc_w2_swz(cb + 5u)] = o5;
        st.w2_t[k_grp][nc_w2_swz(cb + 6u)] = o6;
        st.w2_t[k_grp][nc_w2_swz(cb + 7u)] = o7;
    };

    auto load_s2_pair = [&](uint32_t gb, bool ok, uint32_t col) -> uint16_t {
        if (!ok) return 0x7F7Fu;
        size_t g0 = static_cast<size_t>(gb) << 1;
        uint16_t lo = static_cast<uint16_t>(__ldg(s2_base + g0 * s2_g_stride + tile_col0 + col));
        uint16_t hi = static_cast<uint16_t>(__ldg(s2_base + (g0 + 1u) * s2_g_stride + tile_col0 + col));
        return static_cast<uint16_t>(lo | (hi << 8));
    };

    auto load_and_store_stage = [&](uint32_t buf, uint32_t gb) {
        NcMoeW2Mxf4Stage<N_TILE>& st = smem.stage[buf];
        uint4 mid_v = mid_ok ? st_ld_l2_evict_u4(reinterpret_cast<const uint4*>(mid_ptr + (gb << 5))) : make_uint4(0u, 0u, 0u, 0u);
        uint16_t msc_v = msc_ok ? __ldg(reinterpret_cast<const uint16_t*>(msc_ptr + (gb << 1))) : 0x7F7Fu;
        uint16_t s2_0 = load_s2_pair(gb, s2_0_ok, tid);
        uint16_t s2_1 = (N_TILE == 384) ? load_s2_pair(gb, s2_1_ok, 256u + tid) : 0x7F7Fu;

        uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
        load_w2_8(gb, c8_0_ok, w2_c0_off, a0, a1, a2, a3, a4, a5, a6, a7);
        uint32_t b0, b1, b2, b3, b4, b5, b6, b7;
        if constexpr (N_TILE == 384) {
            load_w2_8(gb, c8_1_ok, w2_c1_off, b0, b1, b2, b3, b4, b5, b6, b7);
        }

        if (tid < 128u) *reinterpret_cast<uint4*>(&st.mid4[p_loc][k16 * 4u]) = mid_v;
        if (tid < 64u) st.mid_sc[tid] = msc_v;
        st.s2[tid] = s2_0;
        store_w2_8(st, c8_0 * 8u, a0, a1, a2, a3, a4, a5, a6, a7);
        if constexpr (N_TILE == 384) {
            if (tid < 128u) st.s2[256u + tid] = s2_1;
            if (lane < 16u) store_w2_8(st, c8_1 * 8u, b0, b1, b2, b3, b4, b5, b6, b7);
        }
    };

    const uint32_t n_blk = inter >> 6;
    if (n_blk > 0u) {
        load_and_store_stage(0u, 0u);
        __syncthreads(); // Stage 0 + `smem.pairs` ready!

        for (uint32_t gb = 0u; gb < n_blk; ++gb) {
            const uint32_t cur = gb & 1u;
            const uint32_t gbn = gb + 1u;

            // Issue global prefetches for `gbn` BEFORE computing `cur`!
            // For `N_TILE == 384` (96 accumulators), skip keeping `q0n..q7n` / `b00..b31` live
            // across the MMA loop so the kernel stays at `STACK: 0` inside 128 regs/thread.
            uint4 mid_nxt = make_uint4(0u, 0u, 0u, 0u);
            uint16_t msc_nxt = 0x7F7Fu;
            uint16_t s2_0_nxt = 0x7F7Fu;
            uint32_t r0n = 0u, r1n = 0u, r2n = 0u, r3n = 0u, r4n = 0u, r5n = 0u, r6n = 0u, r7n = 0u;
            if (gbn < n_blk) {
                if (mid_ok) mid_nxt = st_ld_l2_evict_u4(reinterpret_cast<const uint4*>(mid_ptr + (gbn << 5)));
                if (msc_ok) msc_nxt = __ldg(reinterpret_cast<const uint16_t*>(msc_ptr + (gbn << 1)));
                if constexpr (N_TILE == 256) {
                    s2_0_nxt = load_s2_pair(gbn, s2_0_ok, tid);
                    load_w2_8(gbn, c8_0_ok, w2_c0_off, r0n, r1n, r2n, r3n, r4n, r5n, r6n, r7n);
                }
            }

            const NcMoeW2Mxf4Stage<N_TILE>& st = smem.stage[cur];
            if constexpr (N_TILE == 256) {
                uint32_t b00 = st.mid4[p_base + g][t4];
                uint32_t b01 = st.mid4[p_base + g][4u + t4];
                uint32_t sb0 = static_cast<uint32_t>(st.mid_sc[p_base + g]);
                uint32_t b10 = 0u, b11 = 0u, sb1 = 0x7F7Fu;
                if (has_hi0) {
                    b10 = st.mid4[p_base + 8u + g][t4];
                    b11 = st.mid4[p_base + 8u + g][4u + t4];
                    sb1 = static_cast<uint32_t>(st.mid_sc[p_base + 8u + g]);
                }
                uint32_t b20 = 0u, b21 = 0u, sb2 = 0x7F7Fu;
                uint32_t b30 = 0u, b31 = 0u, sb3 = 0x7F7Fu;
                if (has_p1) {
                    b20 = st.mid4[p_base + 16u + g][t4];
                    b21 = st.mid4[p_base + 16u + g][4u + t4];
                    sb2 = static_cast<uint32_t>(st.mid_sc[p_base + 16u + g]);
                    if (has_hi1) {
                        b30 = st.mid4[p_base + 24u + g][t4];
                        b31 = st.mid4[p_base + 24u + g][4u + t4];
                        sb3 = static_cast<uint32_t>(st.mid_sc[p_base + 24u + g]);
                    }
                }

                #pragma unroll
                for (uint32_t ct = 0u; ct < MAX_CT; ++ct) {
                    if (ct >= n_ct) break;
                    uint32_t col_w = warp_col_base + ct * 16u;
                    if (tile_col0 + col_w >= hidden) continue;
                    uint32_t sl_c = nc_w2_swz(col_w + g);
                    uint32_t sh_c = nc_w2_swz(col_w + 8u + g);
                    uint32_t a0 = st.w2_t[t4][sl_c];
                    uint32_t a2 = st.w2_t[4u + t4][sl_c];
                    uint32_t a1 = st.w2_t[t4][sh_c];
                    uint32_t a3 = st.w2_t[4u + t4][sh_c];
                    uint32_t sa = (t4 == 0u) ? static_cast<uint32_t>(st.s2[col_w + g]) : static_cast<uint32_t>(st.s2[col_w + 8u + g]);

                    nc_mma_m16n8k64_e2m1_e2m1(c0[ct].v[0], c0[ct].v[1], c0[ct].v[2], c0[ct].v[3], a0, a1, a2, a3, b00, b01, sa, sb0);
                    if (has_hi0) {
                        nc_mma_m16n8k64_e2m1_e2m1(c0[ct].v[4], c0[ct].v[5], c0[ct].v[6], c0[ct].v[7], a0, a1, a2, a3, b10, b11, sa, sb1);
                    }
                    if (has_p1) {
                        nc_mma_m16n8k64_e2m1_e2m1(c1[ct].v[0], c1[ct].v[1], c1[ct].v[2], c1[ct].v[3], a0, a1, a2, a3, b20, b21, sa, sb2);
                        if (has_hi1) {
                            nc_mma_m16n8k64_e2m1_e2m1(c1[ct].v[4], c1[ct].v[5], c1[ct].v[6], c1[ct].v[7], a0, a1, a2, a3, b30, b31, sa, sb3);
                        }
                    }
                }
            } else {
                #pragma unroll
                for (uint32_t ct = 0u; ct < MAX_CT; ++ct) {
                    if (ct >= n_ct) break;
                    uint32_t col_w = warp_col_base + ct * 16u;
                    if (tile_col0 + col_w >= hidden) continue;
                    uint32_t sl_c = nc_w2_swz(col_w + g);
                    uint32_t sh_c = nc_w2_swz(col_w + 8u + g);
                    uint32_t a0 = st.w2_t[t4][sl_c];
                    uint32_t a2 = st.w2_t[4u + t4][sl_c];
                    uint32_t a1 = st.w2_t[t4][sh_c];
                    uint32_t a3 = st.w2_t[4u + t4][sh_c];
                    uint32_t sa = (t4 == 0u) ? static_cast<uint32_t>(st.s2[col_w + g]) : static_cast<uint32_t>(st.s2[col_w + 8u + g]);

                    uint32_t pr0 = p_base + g;
                    nc_mma_m16n8k64_e2m1_e2m1(
                        c0[ct].v[0], c0[ct].v[1], c0[ct].v[2], c0[ct].v[3],
                        a0, a1, a2, a3,
                        st.mid4[pr0][t4], st.mid4[pr0][4u + t4],
                        sa, static_cast<uint32_t>(st.mid_sc[pr0]));
                    if (has_hi0) {
                        uint32_t pr1 = pr0 + 8u;
                        nc_mma_m16n8k64_e2m1_e2m1(
                            c0[ct].v[4], c0[ct].v[5], c0[ct].v[6], c0[ct].v[7],
                            a0, a1, a2, a3,
                            st.mid4[pr1][t4], st.mid4[pr1][4u + t4],
                            sa, static_cast<uint32_t>(st.mid_sc[pr1]));
                    }
                    if (has_p1) {
                        uint32_t pr2 = pr0 + 16u;
                        nc_mma_m16n8k64_e2m1_e2m1(
                            c1[ct].v[0], c1[ct].v[1], c1[ct].v[2], c1[ct].v[3],
                            a0, a1, a2, a3,
                            st.mid4[pr2][t4], st.mid4[pr2][4u + t4],
                            sa, static_cast<uint32_t>(st.mid_sc[pr2]));
                        if (has_hi1) {
                            uint32_t pr3 = pr0 + 24u;
                            nc_mma_m16n8k64_e2m1_e2m1(
                                c1[ct].v[4], c1[ct].v[5], c1[ct].v[6], c1[ct].v[7],
                                a0, a1, a2, a3,
                                st.mid4[pr3][t4], st.mid4[pr3][4u + t4],
                                sa, static_cast<uint32_t>(st.mid_sc[pr3]));
                        }
                    }
                }
            }

            if (gbn < n_blk) {
                NcMoeW2Mxf4Stage<N_TILE>& stn = smem.stage[cur ^ 1u];
                if (tid < 128u) *reinterpret_cast<uint4*>(&stn.mid4[p_loc][k16 * 4u]) = mid_nxt;
                if (tid < 64u) stn.mid_sc[tid] = msc_nxt;
                if constexpr (N_TILE == 256) {
                    stn.s2[tid] = s2_0_nxt;
                    store_w2_8(stn, c8_0 * 8u, r0n, r1n, r2n, r3n, r4n, r5n, r6n, r7n);
                } else {
                    stn.s2[tid] = load_s2_pair(gbn, s2_0_ok, tid);
                    if (tid < 128u) stn.s2[256u + tid] = load_s2_pair(gbn, s2_1_ok, 256u + tid);
                    load_w2_8(gbn, c8_0_ok, w2_c0_off, r0n, r1n, r2n, r3n, r4n, r5n, r6n, r7n);
                    store_w2_8(stn, c8_0 * 8u, r0n, r1n, r2n, r3n, r4n, r5n, r6n, r7n);
                    if (lane < 16u) {
                        load_w2_8(gbn, c8_1_ok, w2_c1_off, r0n, r1n, r2n, r3n, r4n, r5n, r6n, r7n);
                        store_w2_8(stn, c8_1 * 8u, r0n, r1n, r2n, r3n, r4n, r5n, r6n, r7n);
                    }
                }
                __syncthreads(); // Only 64 barriers for inter = 4096!
            }
        }
        __syncthreads();
    } else {
        __syncthreads();
    }

    // Coalesced float4/bf16 epilogue staged through `smem.stage[0].w2_t` (>= 8,192 B, 0 extra SMEM!).
    float (*s_out)[16][16] = reinterpret_cast<float (*)[16][16]>(&smem.stage[0].w2_t[0][0]);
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
                size_t dst_off = static_cast<size_t>(smem.pairs[p_off_local + mr]) * hidden + dst_col;
                float4 v = *reinterpret_cast<const float4*>(&s_out[wid][mr][c4]);
                if constexpr (TMP_BF16) {
                    st_st_cs_u2(reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(tmp_raw) + dst_off),
                                make_uint2(pack_bf16x2_rne(v.x, v.y), pack_bf16x2_rne(v.z, v.w)));
                } else {
                    st_st_cs_f4(reinterpret_cast<float4*>(reinterpret_cast<float*>(tmp_raw) + dst_off), v);
                }
            }
        }
        __syncwarp();
    };
    #pragma unroll
    for (uint32_t ct = 0u; ct < MAX_CT; ++ct) {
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

// Row-major (`v0`) counterpart of `w2_mxfp4_p64_mxf4`.
template <int N_TILE, bool TMP_BF16>
__device__ __forceinline__ void nc_moe_w2_row_major_mxf4_p64(
    void* __restrict__ tmp_raw,
    const uint8_t* __restrict__ mid4,
    const uint8_t* __restrict__ mid_sc,
    const uint8_t* __restrict__ slab,
    const ExpertSlabHeaderGpu* __restrict__ hdr,
    const uint32_t* __restrict__ exp_pairs,
    uint32_t tile_col0,
    uint32_t p0,
    uint32_t np,
    uint32_t hidden,
    uint32_t inter,
    NcMoeW2Mxf4Smem<N_TILE>& smem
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
    uint32_t n_blk = inter >> 6;
    constexpr uint32_t CT_PER_WARP = (N_TILE == 384) ? 3u : 2u;

    for (uint32_t ct = 0u; ct < CT_PER_WARP; ++ct) {
        uint32_t n0 = tile_col0 + wid * (CT_PER_WARP * 16u) + ct * 16u;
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
            uint32_t off_lo = (b << 5) + t4 * 4u;
            uint32_t a0 = blo ? __ldg(reinterpret_cast<const uint32_t*>(w_lo + off_lo)) : 0u;
            uint32_t a2 = blo ? __ldg(reinterpret_cast<const uint32_t*>(w_lo + off_lo + 16u)) : 0u;
            uint32_t a1 = bhi ? __ldg(reinterpret_cast<const uint32_t*>(w_hi + off_lo)) : 0u;
            uint32_t a3 = bhi ? __ldg(reinterpret_cast<const uint32_t*>(w_hi + off_lo + 16u)) : 0u;
            uint32_t sa = (t4 == 0u)
                ? (blo ? static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(s_lo + (b << 1)))) : 0x7F7Fu)
                : (bhi ? static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(s_hi + (b << 1)))) : 0x7F7Fu);
            #pragma unroll
            for (uint32_t pt = 0u; pt < 4u; ++pt) {
                uint32_t p_base = pt * 16u;
                if (p_base >= np) break;
                uint32_t m_cnt = np - p_base;
                bool ok0 = g < m_cnt;
                uint32_t mr0 = p0 + p_base + g;
                uint32_t b0 = ok0 ? __ldg(reinterpret_cast<const uint32_t*>(mid4 + static_cast<size_t>(mr0) * wrow + off_lo)) : 0u;
                uint32_t b1 = ok0 ? __ldg(reinterpret_cast<const uint32_t*>(mid4 + static_cast<size_t>(mr0) * wrow + off_lo + 16u)) : 0u;
                uint32_t sb0 = ok0 ? static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(mid_sc + static_cast<size_t>(mr0) * srow + (b << 1)))) : 0x7F7Fu;
                nc_mma_m16n8k64_e2m1_e2m1(c[pt].v[0], c[pt].v[1], c[pt].v[2], c[pt].v[3], a0, a1, a2, a3, b0, b1, sa, sb0);
                if (m_cnt > 8u) {
                    bool ok1 = (8u + g) < m_cnt;
                    uint32_t mr1 = p0 + p_base + 8u + g;
                    uint32_t b2 = ok1 ? __ldg(reinterpret_cast<const uint32_t*>(mid4 + static_cast<size_t>(mr1) * wrow + off_lo)) : 0u;
                    uint32_t b3 = ok1 ? __ldg(reinterpret_cast<const uint32_t*>(mid4 + static_cast<size_t>(mr1) * wrow + off_lo + 16u)) : 0u;
                    uint32_t sb1 = ok1 ? static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(mid_sc + static_cast<size_t>(mr1) * srow + (b << 1)))) : 0x7F7Fu;
                    nc_mma_m16n8k64_e2m1_e2m1(c[pt].v[4], c[pt].v[5], c[pt].v[6], c[pt].v[7], a0, a1, a2, a3, b2, b3, sa, sb1);
                }
            }
        }

        uint32_t cm0 = t4 * 2u, cm1 = cm0 + 1u, cm2 = 8u + cm0, cm3 = cm2 + 1u;
        auto store_tmp = [&](uint32_t pair_idx, uint32_t col, float val) {
            size_t off = static_cast<size_t>(pair_idx) * hidden + col;
            if constexpr (TMP_BF16) {
                reinterpret_cast<uint16_t*>(tmp_raw)[off] = f32_to_bf16_rne(val);
            } else {
                reinterpret_cast<float*>(tmp_raw)[off] = val;
            }
        };
        #pragma unroll
        for (uint32_t pt = 0u; pt < 4u; ++pt) {
            uint32_t p_base = pt * 16u;
            if (p_base >= np) break;
            if (blo) {
                if (p_base + cm0 < np) store_tmp(smem.pairs[p_base + cm0], nl, c[pt].v[0]);
                if (p_base + cm1 < np) store_tmp(smem.pairs[p_base + cm1], nl, c[pt].v[1]);
                if (p_base + cm2 < np) store_tmp(smem.pairs[p_base + cm2], nl, c[pt].v[4]);
                if (p_base + cm3 < np) store_tmp(smem.pairs[p_base + cm3], nl, c[pt].v[5]);
            }
            if (bhi) {
                if (p_base + cm0 < np) store_tmp(smem.pairs[p_base + cm0], nh, c[pt].v[2]);
                if (p_base + cm1 < np) store_tmp(smem.pairs[p_base + cm1], nh, c[pt].v[3]);
                if (p_base + cm2 < np) store_tmp(smem.pairs[p_base + cm2], nh, c[pt].v[6]);
                if (p_base + cm3 < np) store_tmp(smem.pairs[p_base + cm3], nh, c[pt].v[7]);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_nemochonk_moe_w2_mxfp4_p64_mxf4(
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
    __shared__ NcMoeW2Mxf4Smem<256> mxf4_smem;
    uint32_t wi = blockIdx.y;
    uint32_t tile_col0 = blockIdx.x * 256u;
    uint32_t np = work[wi * 4u + 2u];
    if (np == 0u) return;
    uint32_t slot = work[wi * 4u + 0u];
    uint32_t p0 = work[wi * 4u + 1u];
    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint8_t* mid4 = mid_buf;
    const uint8_t* mid_sc = mid_buf + mid_sc_off;
    if (hdr->_reserved[0] == 1u) {
        nc_moe_w2_neuron_major_mxf4_p64<256, false>(tmp, mid4, mid_sc, slab, hdr, pairs + p0, tile_col0, p0, np, hidden, inter, mxf4_smem);
    } else {
        nc_moe_w2_row_major_mxf4_p64<256, false>(tmp, mid4, mid_sc, slab, hdr, pairs + p0, tile_col0, p0, np, hidden, inter, mxf4_smem);
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_nemochonk_moe_w2_mxfp4_p64_mxf4_bf16tmp(
    uint16_t* __restrict__ tmp,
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
    __shared__ NcMoeW2Mxf4Smem<256> mxf4_smem;
    uint32_t wi = blockIdx.y;
    uint32_t tile_col0 = blockIdx.x * 256u;
    uint32_t np = work[wi * 4u + 2u];
    if (np == 0u) return;
    uint32_t slot = work[wi * 4u + 0u];
    uint32_t p0 = work[wi * 4u + 1u];
    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint8_t* mid4 = mid_buf;
    const uint8_t* mid_sc = mid_buf + mid_sc_off;
    if (hdr->_reserved[0] == 1u) {
        nc_moe_w2_neuron_major_mxf4_p64<256, true>(tmp, mid4, mid_sc, slab, hdr, pairs + p0, tile_col0, p0, np, hidden, inter, mxf4_smem);
    } else {
        nc_moe_w2_row_major_mxf4_p64<256, true>(tmp, mid4, mid_sc, slab, hdr, pairs + p0, tile_col0, p0, np, hidden, inter, mxf4_smem);
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_nemochonk_moe_w2_mxfp4_p64_mxf4_n384(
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
    __shared__ NcMoeW2Mxf4Smem<384> mxf4_smem;
    uint32_t wi = blockIdx.y;
    uint32_t tile_col0 = blockIdx.x * 384u;
    uint32_t np = work[wi * 4u + 2u];
    if (np == 0u) return;
    uint32_t slot = work[wi * 4u + 0u];
    uint32_t p0 = work[wi * 4u + 1u];
    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint8_t* mid4 = mid_buf;
    const uint8_t* mid_sc = mid_buf + mid_sc_off;
    if (hdr->_reserved[0] == 1u) {
        nc_moe_w2_neuron_major_mxf4_p64<384, false>(tmp, mid4, mid_sc, slab, hdr, pairs + p0, tile_col0, p0, np, hidden, inter, mxf4_smem);
    } else {
        nc_moe_w2_row_major_mxf4_p64<384, false>(tmp, mid4, mid_sc, slab, hdr, pairs + p0, tile_col0, p0, np, hidden, inter, mxf4_smem);
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_nemochonk_moe_w2_mxfp4_p64_mxf4_n384_bf16tmp(
    uint16_t* __restrict__ tmp,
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
    __shared__ NcMoeW2Mxf4Smem<384> mxf4_smem;
    uint32_t wi = blockIdx.y;
    uint32_t tile_col0 = blockIdx.x * 384u;
    uint32_t np = work[wi * 4u + 2u];
    if (np == 0u) return;
    uint32_t slot = work[wi * 4u + 0u];
    uint32_t p0 = work[wi * 4u + 1u];
    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint8_t* mid4 = mid_buf;
    const uint8_t* mid_sc = mid_buf + mid_sc_off;
    if (hdr->_reserved[0] == 1u) {
        nc_moe_w2_neuron_major_mxf4_p64<384, true>(tmp, mid4, mid_sc, slab, hdr, pairs + p0, tile_col0, p0, np, hidden, inter, mxf4_smem);
    } else {
        nc_moe_w2_row_major_mxf4_p64<384, true>(tmp, mid4, mid_sc, slab, hdr, pairs + p0, tile_col0, p0, np, hidden, inter, mxf4_smem);
    }
}

// ============================================================================
// Wave 19A: L2-Coherent `p128` (`MAX_P = 128`, `N_TILE = 128`) Prefill MoE W2
// (`grid = (ceil(hidden / 128), n_launch_work, 1) = (6, n_work, 1)`!)
// At 1-2 CTAs/SM on 48 SMs (GB10), only 8-16 concurrent work items (13.4-24 MB <= 24 MB L2)
// stay resident so consecutive `wi, wi+1` of hot experts hit 100% in L2!
// ============================================================================
__device__ __forceinline__ uint32_t nc_w2_swz128(uint32_t col) {
    return col ^ ((col >> 5) & 3u);
}

struct NcMoeW2Mxf8P128Stage {
    uint32_t mid8[128][12];   // 6,144 B (16B aligned, stride 12 words = 0 bank conflicts!)
    uint8_t  mid_sc[128];     //   128 B
    uint8_t  s2[128];         //   128 B
    uint32_t w2_t[8][136];    // 4,352 B (swizzled `nc_w2_swz128` = 0 bank conflicts on store & load!)
};

struct NcMoeW2Mxf8P128Smem {
    uint32_t pairs[128];            //    512 B
    NcMoeW2Mxf8P128Stage stage[2];  // 21,504 B -> 22,016 B total (< 24 KiB, 2 CTAs/SM!)
};

template <bool TMP_BF16>
__device__ __forceinline__ void nc_moe_w2_neuron_major_mxf8_p128(
    void* __restrict__ tmp_raw,
    const uint8_t* __restrict__ mid8,
    const uint8_t* __restrict__ mid_sc,
    const uint8_t* __restrict__ slab,
    const ExpertSlabHeaderGpu* __restrict__ hdr,
    const uint32_t* __restrict__ exp_pairs,
    uint32_t tile_col0,
    uint32_t p0,
    uint32_t np,
    uint32_t hidden,
    uint32_t inter,
    NcMoeW2Mxf8P128Smem& smem
) {
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t g = lane >> 2;
    uint32_t t4 = lane & 3u;

    if (tid < np) smem.pairs[tid] = __ldg(exp_pairs + tid);

    const uint8_t* w2_base = slab + hdr->w2_weight_offset;
    const uint8_t* s2_base = slab + hdr->w2_scale_offset;
    const size_t w2_k_stride = static_cast<size_t>(hidden >> 1);
    const size_t s2_g_stride = static_cast<size_t>(hidden);
    const size_t sc_row_stride = static_cast<size_t>(inter >> 5);

    // 256 threads load 32 K-rows x 128 cols (2048 B = 512 x u32):
    // 8 k-groups x 2 k-sub-halves (2 rows each) x 16 col-groups (8 cols = 4 B each, 64 B coalesced per row!).
    const uint32_t k_grp = wid;              // 0..7 -> K-rows [k_grp*4 .. k_grp*4+3]
    const uint32_t k_sub = lane >> 4;        // 0 or 1 -> K-rows [k_sub*2 .. k_sub*2+1]
    const uint32_t c8 = lane & 15u;          // 0..15 -> cols [c8*8 .. c8*8+7]
    const bool c8_ok = (tile_col0 + c8 * 8u) < hidden;
    const size_t w2_c_off = static_cast<size_t>((tile_col0 + c8 * 8u) >> 1);
    const bool s2_ok = (tid < 128u) && ((tile_col0 + tid) < hidden);

    // All 256 threads load `mid8[0..np-1]` (128 pairs x 32 B = 4,096 B = 256 x uint4!).
    const uint32_t p_loc = tid >> 1;         // 0..127
    const uint32_t k16 = tid & 1u;           // 0 or 1 -> 16 B
    const bool mid_ok = (p_loc < np);
    const uint8_t* mid_ptr = mid_ok ? (mid8 + static_cast<size_t>(p0 + p_loc) * inter + k16 * 16u) : nullptr;
    const bool msc_ok = (tid < np);
    const uint8_t* msc_ptr = msc_ok ? (mid_sc + static_cast<size_t>(p0 + tid) * sc_row_stride) : nullptr;

    // Partition 8 warps across `M <= 128, N = 128`:
    //   np > 64: 4 pair-groups (32p) x 2 col-groups (64c = 4 tiles)
    //   33..64:  2 pair-groups (32p) x 4 col-groups (32c = 2 tiles)
    //   1..32:   1 pair-group  (32p) x 8 col-groups (16c = 1 tile)
    uint32_t p_grp, c_grp, warp_col_base, n_ct;
    if (np > 64u) {
        p_grp = wid >> 1;
        c_grp = wid & 1u;
        warp_col_base = c_grp * 64u;
        n_ct = 4u;
    } else if (np > 32u) {
        p_grp = wid >> 2;
        c_grp = wid & 3u;
        warp_col_base = c_grp * 32u;
        n_ct = 2u;
    } else {
        p_grp = 0u;
        c_grp = wid;
        warp_col_base = c_grp * 16u;
        n_ct = 1u;
    }
    const uint32_t p_base = p_grp * 32u;
    const uint32_t m_cnt = (np > p_base) ? min(32u, np - p_base) : 0u;
    const bool has_p0 = (m_cnt > 0u);
    const bool has_hi0 = (m_cnt > 8u);
    const bool has_p1 = (m_cnt > 16u);
    const bool has_hi1 = (m_cnt > 24u);

    MmaTile16x16 c0[4], c1[4];
    #pragma unroll
    for (uint32_t ct = 0u; ct < 4u; ++ct) {
        c0[ct] = mma_zero();
        c1[ct] = mma_zero();
    }

    auto load_w2_2 = [&](uint32_t gb, uint32_t& r0, uint32_t& r1) {
        if (c8_ok) {
            size_t k0 = static_cast<size_t>((gb << 5) + k_grp * 4u + k_sub * 2u);
            r0 = st_ld_noalloc_u32(reinterpret_cast<const uint32_t*>(w2_base + (k0 + 0u) * w2_k_stride + w2_c_off));
            r1 = st_ld_noalloc_u32(reinterpret_cast<const uint32_t*>(w2_base + (k0 + 1u) * w2_k_stride + w2_c_off));
        } else {
            r0 = r1 = 0u;
        }
    };

    auto store_stage = [&](uint32_t buf, uint4 mid_v, uint8_t msc_v, uint8_t s2_v, uint32_t r0, uint32_t r1) {
        NcMoeW2Mxf8P128Stage& st = smem.stage[buf];
        *reinterpret_cast<uint4*>(&st.mid8[p_loc][k16 * 4u]) = mid_v;
        if (tid < 128u) {
            st.mid_sc[tid] = msc_v;
            st.s2[tid] = s2_v;
        }
        uint32_t p_01 = __byte_perm(r0, r1, 0x5140u);
        uint32_t p_23 = __byte_perm(r0, r1, 0x7362u);
        uint32_t s = __shfl_xor_sync(0xFFFFFFFFu, (k_sub == 0u) ? p_23 : p_01, 16);
        uint32_t lo_p = (k_sub == 0u) ? p_01 : s;
        uint32_t hi_p = (k_sub == 0u) ? s : p_23;
        uint32_t u0 = __byte_perm(lo_p, hi_p, 0x5410u);
        uint32_t u1 = __byte_perm(lo_p, hi_p, 0x7632u);
        uint32_t col_out = c8 * 8u + k_sub * 4u;
        st.w2_t[k_grp][nc_w2_swz128(col_out + 0u)] = (u0 & 0x0F0F0F0Fu) << 2;
        st.w2_t[k_grp][nc_w2_swz128(col_out + 1u)] = (u0 & 0xF0F0F0F0u) >> 2;
        st.w2_t[k_grp][nc_w2_swz128(col_out + 2u)] = (u1 & 0x0F0F0F0Fu) << 2;
        st.w2_t[k_grp][nc_w2_swz128(col_out + 3u)] = (u1 & 0xF0F0F0F0u) >> 2;
    };

    const uint32_t n_blk = inter >> 5;
    if (n_blk > 0u) {
        uint4 mid_v = mid_ok ? __ldg(reinterpret_cast<const uint4*>(mid_ptr)) : make_uint4(0u, 0u, 0u, 0u);
        uint8_t msc_v = msc_ok ? __ldg(msc_ptr) : 127u;
        uint8_t s2_v = s2_ok ? __ldg(s2_base + tile_col0 + tid) : 127u;
        uint32_t r0, r1;
        load_w2_2(0u, r0, r1);
        store_stage(0u, mid_v, msc_v, s2_v, r0, r1);
        __syncthreads();

        for (uint32_t gb = 0u; gb < n_blk; ++gb) {
            const uint32_t cur = gb & 1u;
            const uint32_t gbn = gb + 1u;
            uint4 mid_nxt = make_uint4(0u, 0u, 0u, 0u);
            uint8_t msc_nxt = 127u;
            uint8_t s2_nxt = 127u;
            uint32_t r0n = 0u, r1n = 0u;
            if (gbn < n_blk) {
                if (mid_ok) mid_nxt = st_ld_l2_evict_u4(reinterpret_cast<const uint4*>(mid_ptr + (gbn << 5)));
                if (msc_ok) msc_nxt = __ldg(msc_ptr + gbn);
                if (s2_ok) s2_nxt = __ldg(s2_base + static_cast<size_t>(gbn) * s2_g_stride + tile_col0 + tid);
                load_w2_2(gbn, r0n, r1n);
            }

            if (has_p0) {
                const NcMoeW2Mxf8P128Stage& st = smem.stage[cur];
                uint32_t b00 = st.mid8[p_base + g][t4];
                uint32_t b01 = st.mid8[p_base + g][4u + t4];
                uint32_t sb0 = static_cast<uint32_t>(st.mid_sc[p_base + g]);
                uint32_t b10 = 0u, b11 = 0u, sb1 = 127u;
                if (has_hi0) {
                    b10 = st.mid8[p_base + 8u + g][t4];
                    b11 = st.mid8[p_base + 8u + g][4u + t4];
                    sb1 = static_cast<uint32_t>(st.mid_sc[p_base + 8u + g]);
                }
                uint32_t b20 = 0u, b21 = 0u, sb2 = 127u;
                uint32_t b30 = 0u, b31 = 0u, sb3 = 127u;
                if (has_p1) {
                    b20 = st.mid8[p_base + 16u + g][t4];
                    b21 = st.mid8[p_base + 16u + g][4u + t4];
                    sb2 = static_cast<uint32_t>(st.mid_sc[p_base + 16u + g]);
                    if (has_hi1) {
                        b30 = st.mid8[p_base + 24u + g][t4];
                        b31 = st.mid8[p_base + 24u + g][4u + t4];
                        sb3 = static_cast<uint32_t>(st.mid_sc[p_base + 24u + g]);
                    }
                }

                #pragma unroll
                for (uint32_t ct = 0u; ct < 4u; ++ct) {
                    if (ct >= n_ct) break;
                    uint32_t col_w = warp_col_base + ct * 16u;
                    if (tile_col0 + col_w >= hidden) continue;
                    uint32_t sl_c = nc_w2_swz128(col_w + g);
                    uint32_t sh_c = nc_w2_swz128(col_w + 8u + g);
                    uint32_t a0 = st.w2_t[t4][sl_c];
                    uint32_t a2 = st.w2_t[4u + t4][sl_c];
                    uint32_t a1 = st.w2_t[t4][sh_c];
                    uint32_t a3 = st.w2_t[4u + t4][sh_c];
                    uint32_t sa = (t4 == 0u) ? static_cast<uint32_t>(st.s2[col_w + g]) : static_cast<uint32_t>(st.s2[col_w + 8u + g]);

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
            }

            if (gbn < n_blk) {
                store_stage(cur ^ 1u, mid_nxt, msc_nxt, s2_nxt, r0n, r1n);
                __syncthreads();
            }
        }
        __syncthreads();
    } else {
        __syncthreads();
    }

    if (!has_p0) return;
    // Reuse full `smem.stage[0]` (10,752 B >= 8*16*16*4 = 8,192 B, ZERO extra SMEM!).
    float (*s_out)[16][16] = reinterpret_cast<float (*)[16][16]>(&smem.stage[0]);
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
                size_t dst_off = static_cast<size_t>(smem.pairs[p_off_local + mr]) * hidden + dst_col;
                float4 v = *reinterpret_cast<const float4*>(&s_out[wid][mr][c4]);
                if constexpr (TMP_BF16) {
                    st_st_cs_u2(reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(tmp_raw) + dst_off),
                                make_uint2(pack_bf16x2_rne(v.x, v.y), pack_bf16x2_rne(v.z, v.w)));
                } else {
                    st_st_cs_f4(reinterpret_cast<float4*>(reinterpret_cast<float*>(tmp_raw) + dst_off), v);
                }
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

template <bool TMP_BF16>
__device__ __forceinline__ void nc_moe_w2_row_major_mxf8_p128(
    void* __restrict__ tmp_raw,
    const uint8_t* __restrict__ mid8,
    const uint8_t* __restrict__ mid_sc,
    const uint8_t* __restrict__ slab,
    const ExpertSlabHeaderGpu* __restrict__ hdr,
    const uint32_t* __restrict__ exp_pairs,
    uint32_t tile_col0,
    uint32_t p0,
    uint32_t np,
    uint32_t hidden,
    uint32_t inter,
    NcMoeW2Mxf8P128Smem& smem
) {
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t g = lane >> 2;
    uint32_t t4 = lane & 3u;

    if (tid < np) smem.pairs[tid] = __ldg(exp_pairs + tid);
    __syncthreads();

    uint32_t n0 = tile_col0 + wid * 16u;
    if (n0 >= hidden) return;
    const uint8_t* w_base = slab + hdr->w2_weight_offset;
    const uint8_t* s_base = slab + hdr->w2_scale_offset;
    size_t wrow = inter >> 1;
    size_t srow = inter >> 5;
    uint32_t n_blk = inter >> 5;

    uint32_t nl = n0 + g;
    uint32_t nh = nl + 8u;
    bool blo = nl < hidden;
    bool bhi = nh < hidden;
    const uint8_t* w_lo = w_base + static_cast<size_t>(blo ? nl : 0u) * wrow;
    const uint8_t* w_hi = w_base + static_cast<size_t>(bhi ? nh : 0u) * wrow;
    const uint8_t* s_lo = s_base + static_cast<size_t>(blo ? nl : 0u) * srow;
    const uint8_t* s_hi = s_base + static_cast<size_t>(bhi ? nh : 0u) * srow;

    MmaTile16x16 c[8];
    #pragma unroll
    for (uint32_t pt = 0u; pt < 8u; ++pt) c[pt] = mma_zero();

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
        for (uint32_t pt = 0u; pt < 8u; ++pt) {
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
    auto store_tmp = [&](uint32_t pair_idx, uint32_t col, float val) {
        size_t off = static_cast<size_t>(pair_idx) * hidden + col;
        if constexpr (TMP_BF16) {
            reinterpret_cast<uint16_t*>(tmp_raw)[off] = f32_to_bf16_rne(val);
        } else {
            reinterpret_cast<float*>(tmp_raw)[off] = val;
        }
    };
    #pragma unroll
    for (uint32_t pt = 0u; pt < 8u; ++pt) {
        uint32_t p_base = pt * 16u;
        if (p_base >= np) break;
        if (blo) {
            if (p_base + cm0 < np) store_tmp(smem.pairs[p_base + cm0], nl, c[pt].v[0]);
            if (p_base + cm1 < np) store_tmp(smem.pairs[p_base + cm1], nl, c[pt].v[1]);
            if (p_base + cm2 < np) store_tmp(smem.pairs[p_base + cm2], nl, c[pt].v[4]);
            if (p_base + cm3 < np) store_tmp(smem.pairs[p_base + cm3], nl, c[pt].v[5]);
        }
        if (bhi) {
            if (p_base + cm0 < np) store_tmp(smem.pairs[p_base + cm0], nh, c[pt].v[2]);
            if (p_base + cm1 < np) store_tmp(smem.pairs[p_base + cm1], nh, c[pt].v[3]);
            if (p_base + cm2 < np) store_tmp(smem.pairs[p_base + cm2], nh, c[pt].v[6]);
            if (p_base + cm3 < np) store_tmp(smem.pairs[p_base + cm3], nh, c[pt].v[7]);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_nemochonk_moe_w2_mxfp4_p128_mxf8(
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
    __shared__ NcMoeW2Mxf8P128Smem mxf_smem;
    uint32_t wi = blockIdx.y;
    uint32_t tile_col0 = blockIdx.x * 128u;
    uint32_t np = work[wi * 4u + 2u];
    if (np == 0u) return;
    uint32_t slot = work[wi * 4u + 0u];
    uint32_t p0 = work[wi * 4u + 1u];
    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint8_t* mid8 = mid_buf;
    const uint8_t* mid_sc = mid_buf + mid_sc_off;
    if (hdr->_reserved[0] == 1u) {
        nc_moe_w2_neuron_major_mxf8_p128<false>(tmp, mid8, mid_sc, slab, hdr, pairs + p0, tile_col0, p0, np, hidden, inter, mxf_smem);
    } else {
        nc_moe_w2_row_major_mxf8_p128<false>(tmp, mid8, mid_sc, slab, hdr, pairs + p0, tile_col0, p0, np, hidden, inter, mxf_smem);
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_nemochonk_moe_w2_mxfp4_p128_mxf8_bf16tmp(
    uint16_t* __restrict__ tmp,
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
    __shared__ NcMoeW2Mxf8P128Smem mxf_smem;
    uint32_t wi = blockIdx.y;
    uint32_t tile_col0 = blockIdx.x * 128u;
    uint32_t np = work[wi * 4u + 2u];
    if (np == 0u) return;
    uint32_t slot = work[wi * 4u + 0u];
    uint32_t p0 = work[wi * 4u + 1u];
    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint8_t* mid8 = mid_buf;
    const uint8_t* mid_sc = mid_buf + mid_sc_off;
    if (hdr->_reserved[0] == 1u) {
        nc_moe_w2_neuron_major_mxf8_p128<true>(tmp, mid8, mid_sc, slab, hdr, pairs + p0, tile_col0, p0, np, hidden, inter, mxf_smem);
    } else {
        nc_moe_w2_row_major_mxf8_p128<true>(tmp, mid8, mid_sc, slab, hdr, pairs + p0, tile_col0, p0, np, hidden, inter, mxf_smem);
    }
}

struct NcMoeW2Mxf4P128Stage {
    uint32_t mid4[128][12];   // 6,144 B (16B aligned, stride 12 = 0 bank conflicts!)
    uint16_t mid_sc[128];     //   256 B
    uint16_t s2[128];         //   256 B
    uint32_t w2_t[8][136];    // 4,352 B (swizzled `nc_w2_swz128` = 0 bank conflicts!)
};

struct NcMoeW2Mxf4P128Smem {
    uint32_t pairs[128];            //    512 B
    NcMoeW2Mxf4P128Stage stage[2];  // 22,016 B -> 22,528 B total (< 24 KiB, 2 CTAs/SM!)
};

template <bool TMP_BF16>
__device__ __forceinline__ void nc_moe_w2_neuron_major_mxf4_p128(
    void* __restrict__ tmp_raw,
    const uint8_t* __restrict__ mid4,
    const uint8_t* __restrict__ mid_sc,
    const uint8_t* __restrict__ slab,
    const ExpertSlabHeaderGpu* __restrict__ hdr,
    const uint32_t* __restrict__ exp_pairs,
    uint32_t tile_col0,
    uint32_t p0,
    uint32_t np,
    uint32_t hidden,
    uint32_t inter,
    NcMoeW2Mxf4P128Smem& smem
) {
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t g = lane >> 2;
    uint32_t t4 = lane & 3u;

    if (tid < np) smem.pairs[tid] = __ldg(exp_pairs + tid);

    const uint8_t* w2_base = slab + hdr->w2_weight_offset;
    const uint8_t* s2_base = slab + hdr->w2_scale_offset;
    const size_t w2_k_stride = static_cast<size_t>(hidden >> 1);
    const size_t s2_g_stride = static_cast<size_t>(hidden);
    const size_t mid4_row_stride = static_cast<size_t>(inter >> 1);
    const size_t sc_row_stride = static_cast<size_t>(inter >> 5);

    // 256 threads load 64 K-rows x 128 cols (4096 B = 1024 x u32):
    // 8 k-groups x 2 k-sub-halves (4 rows each) x 16 col-groups (8 cols = 4 B each, 64 B coalesced per row!).
    const uint32_t k_grp = wid;              // 0..7 -> K-rows [k_grp*8 .. k_grp*8+7]
    const uint32_t k_sub = lane >> 4;        // 0 or 1 -> K-rows [k_sub*4 .. k_sub*4+3]
    const uint32_t c8 = lane & 15u;          // 0..15 -> cols [c8*8 .. c8*8+7]
    const bool c8_ok = (tile_col0 + c8 * 8u) < hidden;
    const size_t w2_c_off = static_cast<size_t>((tile_col0 + c8 * 8u) >> 1);
    const bool s2_ok = (tid < 128u) && ((tile_col0 + tid) < hidden);

    // All 256 threads load `mid4[0..np-1]` (128 pairs x 32 B = 4,096 B = 256 x uint4!).
    const uint32_t p_loc = tid >> 1;         // 0..127
    const uint32_t k16 = tid & 1u;           // 0 or 1 -> 16 B
    const bool mid_ok = (p_loc < np);
    const uint8_t* mid_ptr = mid_ok ? (mid4 + static_cast<size_t>(p0 + p_loc) * mid4_row_stride + k16 * 16u) : nullptr;
    const bool msc_ok = (tid < np);
    const uint8_t* msc_ptr = msc_ok ? (mid_sc + static_cast<size_t>(p0 + tid) * sc_row_stride) : nullptr;

    uint32_t p_grp, c_grp, warp_col_base, n_ct;
    if (np > 64u) {
        p_grp = wid >> 1;
        c_grp = wid & 1u;
        warp_col_base = c_grp * 64u;
        n_ct = 4u;
    } else if (np > 32u) {
        p_grp = wid >> 2;
        c_grp = wid & 3u;
        warp_col_base = c_grp * 32u;
        n_ct = 2u;
    } else {
        p_grp = 0u;
        c_grp = wid;
        warp_col_base = c_grp * 16u;
        n_ct = 1u;
    }
    const uint32_t p_base = p_grp * 32u;
    const uint32_t m_cnt = (np > p_base) ? min(32u, np - p_base) : 0u;
    const bool has_p0 = (m_cnt > 0u);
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
            size_t k0 = static_cast<size_t>((gb << 6) + k_grp * 8u + k_sub * 4u);
            r0 = st_ld_noalloc_u32(reinterpret_cast<const uint32_t*>(w2_base + (k0 + 0u) * w2_k_stride + w2_c_off));
            r1 = st_ld_noalloc_u32(reinterpret_cast<const uint32_t*>(w2_base + (k0 + 1u) * w2_k_stride + w2_c_off));
            r2 = st_ld_noalloc_u32(reinterpret_cast<const uint32_t*>(w2_base + (k0 + 2u) * w2_k_stride + w2_c_off));
            r3 = st_ld_noalloc_u32(reinterpret_cast<const uint32_t*>(w2_base + (k0 + 3u) * w2_k_stride + w2_c_off));
        } else {
            r0 = r1 = r2 = r3 = 0u;
        }
    };

    auto store_w2_4 = [&](NcMoeW2Mxf4P128Stage& st, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
        uint32_t p01_01 = __byte_perm(r0, r1, 0x5140u);
        uint32_t p23_01 = __byte_perm(r2, r3, 0x5140u);
        uint32_t u0 = __byte_perm(p01_01, p23_01, 0x5410u);
        uint32_t u1 = __byte_perm(p01_01, p23_01, 0x7632u);
        uint32_t p01_23 = __byte_perm(r0, r1, 0x7362u);
        uint32_t p23_23 = __byte_perm(r2, r3, 0x7362u);
        uint32_t u2 = __byte_perm(p01_23, p23_23, 0x5410u);
        uint32_t u3 = __byte_perm(p01_23, p23_23, 0x7632u);

        uint32_t s_a = __shfl_xor_sync(0xFFFFFFFFu, (k_sub == 0u) ? u2 : u0, 16);
        uint32_t s_b = __shfl_xor_sync(0xFFFFFFFFu, (k_sub == 0u) ? u3 : u1, 16);
        uint32_t lo_a = (k_sub == 0u) ? u0 : s_a;
        uint32_t hi_a = (k_sub == 0u) ? s_a : u2;
        uint32_t lo_b = (k_sub == 0u) ? u1 : s_b;
        uint32_t hi_b = (k_sub == 0u) ? s_b : u3;

        auto pack_pair = [](uint32_t u_lo, uint32_t u_hi, uint32_t& even_out, uint32_t& odd_out) {
            uint32_t el = (u_lo & 0x000F000Fu) | ((u_lo & 0x0F000F00u) >> 4);
            uint32_t eh = (u_hi & 0x000F000Fu) | ((u_hi & 0x0F000F00u) >> 4);
            even_out = __byte_perm(el, eh, 0x6420u);
            uint32_t ol = ((u_lo & 0x00F000F0u) >> 4) | ((u_lo & 0xF000F000u) >> 8);
            uint32_t oh = ((u_hi & 0x00F000F0u) >> 4) | ((u_hi & 0xF000F000u) >> 8);
            odd_out = __byte_perm(ol, oh, 0x6420u);
        };
        uint32_t e0, o0, e1, o1;
        pack_pair(lo_a, hi_a, e0, o0);
        pack_pair(lo_b, hi_b, e1, o1);
        uint32_t col_out = c8 * 8u + k_sub * 4u;
        st.w2_t[k_grp][nc_w2_swz128(col_out + 0u)] = e0;
        st.w2_t[k_grp][nc_w2_swz128(col_out + 1u)] = o0;
        st.w2_t[k_grp][nc_w2_swz128(col_out + 2u)] = e1;
        st.w2_t[k_grp][nc_w2_swz128(col_out + 3u)] = o1;
    };

    auto load_s2_pair = [&](uint32_t gb) -> uint16_t {
        if (!s2_ok) return 0x7F7Fu;
        size_t g0 = static_cast<size_t>(gb) << 1;
        uint16_t lo = static_cast<uint16_t>(__ldg(s2_base + g0 * s2_g_stride + tile_col0 + tid));
        uint16_t hi = static_cast<uint16_t>(__ldg(s2_base + (g0 + 1u) * s2_g_stride + tile_col0 + tid));
        return static_cast<uint16_t>(lo | (hi << 8));
    };

    const uint32_t n_blk = inter >> 6;
    if (n_blk > 0u) {
        {
            NcMoeW2Mxf4P128Stage& st0 = smem.stage[0];
            uint4 mid_v = mid_ok ? __ldg(reinterpret_cast<const uint4*>(mid_ptr)) : make_uint4(0u, 0u, 0u, 0u);
            uint16_t msc_v = msc_ok ? __ldg(reinterpret_cast<const uint16_t*>(msc_ptr)) : 0x7F7Fu;
            uint16_t s2_v = load_s2_pair(0u);
            uint32_t r0, r1, r2, r3;
            load_w2_4(0u, r0, r1, r2, r3);
            *reinterpret_cast<uint4*>(&st0.mid4[p_loc][k16 * 4u]) = mid_v;
            if (tid < 128u) {
                st0.mid_sc[tid] = msc_v;
                st0.s2[tid] = s2_v;
            }
            store_w2_4(st0, r0, r1, r2, r3);
        }
        __syncthreads();

        for (uint32_t gb = 0u; gb < n_blk; ++gb) {
            const uint32_t cur = gb & 1u;
            const uint32_t gbn = gb + 1u;
            uint4 mid_nxt = make_uint4(0u, 0u, 0u, 0u);
            uint16_t msc_nxt = 0x7F7Fu;
            uint16_t s2_nxt = 0x7F7Fu;
            uint32_t r0n = 0u, r1n = 0u, r2n = 0u, r3n = 0u;
            if (gbn < n_blk) {
                if (mid_ok) mid_nxt = st_ld_l2_evict_u4(reinterpret_cast<const uint4*>(mid_ptr + (gbn << 5)));
                if (msc_ok) msc_nxt = __ldg(reinterpret_cast<const uint16_t*>(msc_ptr + (gbn << 1)));
                s2_nxt = load_s2_pair(gbn);
                load_w2_4(gbn, r0n, r1n, r2n, r3n);
            }

            if (has_p0) {
                const NcMoeW2Mxf4P128Stage& st = smem.stage[cur];
                uint32_t b00 = st.mid4[p_base + g][t4];
                uint32_t b01 = st.mid4[p_base + g][4u + t4];
                uint32_t sb0 = static_cast<uint32_t>(st.mid_sc[p_base + g]);
                uint32_t b10 = 0u, b11 = 0u, sb1 = 0x7F7Fu;
                if (has_hi0) {
                    b10 = st.mid4[p_base + 8u + g][t4];
                    b11 = st.mid4[p_base + 8u + g][4u + t4];
                    sb1 = static_cast<uint32_t>(st.mid_sc[p_base + 8u + g]);
                }
                uint32_t b20 = 0u, b21 = 0u, sb2 = 0x7F7Fu;
                uint32_t b30 = 0u, b31 = 0u, sb3 = 0x7F7Fu;
                if (has_p1) {
                    b20 = st.mid4[p_base + 16u + g][t4];
                    b21 = st.mid4[p_base + 16u + g][4u + t4];
                    sb2 = static_cast<uint32_t>(st.mid_sc[p_base + 16u + g]);
                    if (has_hi1) {
                        b30 = st.mid4[p_base + 24u + g][t4];
                        b31 = st.mid4[p_base + 24u + g][4u + t4];
                        sb3 = static_cast<uint32_t>(st.mid_sc[p_base + 24u + g]);
                    }
                }

                #pragma unroll
                for (uint32_t ct = 0u; ct < 4u; ++ct) {
                    if (ct >= n_ct) break;
                    uint32_t col_w = warp_col_base + ct * 16u;
                    if (tile_col0 + col_w >= hidden) continue;
                    uint32_t sl_c = nc_w2_swz128(col_w + g);
                    uint32_t sh_c = nc_w2_swz128(col_w + 8u + g);
                    uint32_t a0 = st.w2_t[t4][sl_c];
                    uint32_t a2 = st.w2_t[4u + t4][sl_c];
                    uint32_t a1 = st.w2_t[t4][sh_c];
                    uint32_t a3 = st.w2_t[4u + t4][sh_c];
                    uint32_t sa = (t4 == 0u) ? static_cast<uint32_t>(st.s2[col_w + g]) : static_cast<uint32_t>(st.s2[col_w + 8u + g]);

                    nc_mma_m16n8k64_e2m1_e2m1(c0[ct].v[0], c0[ct].v[1], c0[ct].v[2], c0[ct].v[3], a0, a1, a2, a3, b00, b01, sa, sb0);
                    if (has_hi0) {
                        nc_mma_m16n8k64_e2m1_e2m1(c0[ct].v[4], c0[ct].v[5], c0[ct].v[6], c0[ct].v[7], a0, a1, a2, a3, b10, b11, sa, sb1);
                    }
                    if (has_p1) {
                        nc_mma_m16n8k64_e2m1_e2m1(c1[ct].v[0], c1[ct].v[1], c1[ct].v[2], c1[ct].v[3], a0, a1, a2, a3, b20, b21, sa, sb2);
                        if (has_hi1) {
                            nc_mma_m16n8k64_e2m1_e2m1(c1[ct].v[4], c1[ct].v[5], c1[ct].v[6], c1[ct].v[7], a0, a1, a2, a3, b30, b31, sa, sb3);
                        }
                    }
                }
            }

            if (gbn < n_blk) {
                NcMoeW2Mxf4P128Stage& stn = smem.stage[cur ^ 1u];
                *reinterpret_cast<uint4*>(&stn.mid4[p_loc][k16 * 4u]) = mid_nxt;
                if (tid < 128u) {
                    stn.mid_sc[tid] = msc_nxt;
                    stn.s2[tid] = s2_nxt;
                }
                store_w2_4(stn, r0n, r1n, r2n, r3n);
                __syncthreads();
            }
        }
        __syncthreads();
    } else {
        __syncthreads();
    }

    if (!has_p0) return;
    float (*s_out)[16][16] = reinterpret_cast<float (*)[16][16]>(&smem.stage[0]);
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
                size_t dst_off = static_cast<size_t>(smem.pairs[p_off_local + mr]) * hidden + dst_col;
                float4 v = *reinterpret_cast<const float4*>(&s_out[wid][mr][c4]);
                if constexpr (TMP_BF16) {
                    st_st_cs_u2(reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(tmp_raw) + dst_off),
                                make_uint2(pack_bf16x2_rne(v.x, v.y), pack_bf16x2_rne(v.z, v.w)));
                } else {
                    st_st_cs_f4(reinterpret_cast<float4*>(reinterpret_cast<float*>(tmp_raw) + dst_off), v);
                }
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

template <bool TMP_BF16>
__device__ __forceinline__ void nc_moe_w2_row_major_mxf4_p128(
    void* __restrict__ tmp_raw,
    const uint8_t* __restrict__ mid4,
    const uint8_t* __restrict__ mid_sc,
    const uint8_t* __restrict__ slab,
    const ExpertSlabHeaderGpu* __restrict__ hdr,
    const uint32_t* __restrict__ exp_pairs,
    uint32_t tile_col0,
    uint32_t p0,
    uint32_t np,
    uint32_t hidden,
    uint32_t inter,
    NcMoeW2Mxf4P128Smem& smem
) {
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t g = lane >> 2;
    uint32_t t4 = lane & 3u;

    if (tid < np) smem.pairs[tid] = __ldg(exp_pairs + tid);
    __syncthreads();

    uint32_t n0 = tile_col0 + wid * 16u;
    if (n0 >= hidden) return;
    const uint8_t* w_base = slab + hdr->w2_weight_offset;
    const uint8_t* s_base = slab + hdr->w2_scale_offset;
    size_t wrow = inter >> 1;
    size_t srow = inter >> 5;
    uint32_t n_blk = inter >> 6;

    uint32_t nl = n0 + g;
    uint32_t nh = nl + 8u;
    bool blo = nl < hidden;
    bool bhi = nh < hidden;
    const uint8_t* w_lo = w_base + static_cast<size_t>(blo ? nl : 0u) * wrow;
    const uint8_t* w_hi = w_base + static_cast<size_t>(bhi ? nh : 0u) * wrow;
    const uint8_t* s_lo = s_base + static_cast<size_t>(blo ? nl : 0u) * srow;
    const uint8_t* s_hi = s_base + static_cast<size_t>(bhi ? nh : 0u) * srow;

    MmaTile16x16 c[8];
    #pragma unroll
    for (uint32_t pt = 0u; pt < 8u; ++pt) c[pt] = mma_zero();

    for (uint32_t b = 0u; b < n_blk; ++b) {
        uint32_t off_lo = (b << 5) + t4 * 4u;
        uint32_t a0 = blo ? __ldg(reinterpret_cast<const uint32_t*>(w_lo + off_lo)) : 0u;
        uint32_t a2 = blo ? __ldg(reinterpret_cast<const uint32_t*>(w_lo + off_lo + 16u)) : 0u;
        uint32_t a1 = bhi ? __ldg(reinterpret_cast<const uint32_t*>(w_hi + off_lo)) : 0u;
        uint32_t a3 = bhi ? __ldg(reinterpret_cast<const uint32_t*>(w_hi + off_lo + 16u)) : 0u;
        uint32_t sa = (t4 == 0u)
            ? (blo ? static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(s_lo + (b << 1)))) : 0x7F7Fu)
            : (bhi ? static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(s_hi + (b << 1)))) : 0x7F7Fu);
        #pragma unroll
        for (uint32_t pt = 0u; pt < 8u; ++pt) {
            uint32_t p_base = pt * 16u;
            if (p_base >= np) break;
            uint32_t m_cnt = np - p_base;
            bool ok0 = g < m_cnt;
            uint32_t mr0 = p0 + p_base + g;
            uint32_t b0 = ok0 ? __ldg(reinterpret_cast<const uint32_t*>(mid4 + static_cast<size_t>(mr0) * wrow + off_lo)) : 0u;
            uint32_t b1 = ok0 ? __ldg(reinterpret_cast<const uint32_t*>(mid4 + static_cast<size_t>(mr0) * wrow + off_lo + 16u)) : 0u;
            uint32_t sb0 = ok0 ? static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(mid_sc + static_cast<size_t>(mr0) * srow + (b << 1)))) : 0x7F7Fu;
            nc_mma_m16n8k64_e2m1_e2m1(c[pt].v[0], c[pt].v[1], c[pt].v[2], c[pt].v[3], a0, a1, a2, a3, b0, b1, sa, sb0);
            if (m_cnt > 8u) {
                bool ok1 = (8u + g) < m_cnt;
                uint32_t mr1 = p0 + p_base + 8u + g;
                uint32_t b2 = ok1 ? __ldg(reinterpret_cast<const uint32_t*>(mid4 + static_cast<size_t>(mr1) * wrow + off_lo)) : 0u;
                uint32_t b3 = ok1 ? __ldg(reinterpret_cast<const uint32_t*>(mid4 + static_cast<size_t>(mr1) * wrow + off_lo + 16u)) : 0u;
                uint32_t sb1 = ok1 ? static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(mid_sc + static_cast<size_t>(mr1) * srow + (b << 1)))) : 0x7F7Fu;
                nc_mma_m16n8k64_e2m1_e2m1(c[pt].v[4], c[pt].v[5], c[pt].v[6], c[pt].v[7], a0, a1, a2, a3, b2, b3, sa, sb1);
            }
        }
    }

    uint32_t cm0 = t4 * 2u, cm1 = cm0 + 1u, cm2 = 8u + cm0, cm3 = cm2 + 1u;
    auto store_tmp = [&](uint32_t pair_idx, uint32_t col, float val) {
        size_t off = static_cast<size_t>(pair_idx) * hidden + col;
        if constexpr (TMP_BF16) {
            reinterpret_cast<uint16_t*>(tmp_raw)[off] = f32_to_bf16_rne(val);
        } else {
            reinterpret_cast<float*>(tmp_raw)[off] = val;
        }
    };
    #pragma unroll
    for (uint32_t pt = 0u; pt < 8u; ++pt) {
        uint32_t p_base = pt * 16u;
        if (p_base >= np) break;
        if (blo) {
            if (p_base + cm0 < np) store_tmp(smem.pairs[p_base + cm0], nl, c[pt].v[0]);
            if (p_base + cm1 < np) store_tmp(smem.pairs[p_base + cm1], nl, c[pt].v[1]);
            if (p_base + cm2 < np) store_tmp(smem.pairs[p_base + cm2], nl, c[pt].v[4]);
            if (p_base + cm3 < np) store_tmp(smem.pairs[p_base + cm3], nl, c[pt].v[5]);
        }
        if (bhi) {
            if (p_base + cm0 < np) store_tmp(smem.pairs[p_base + cm0], nh, c[pt].v[2]);
            if (p_base + cm1 < np) store_tmp(smem.pairs[p_base + cm1], nh, c[pt].v[3]);
            if (p_base + cm2 < np) store_tmp(smem.pairs[p_base + cm2], nh, c[pt].v[6]);
            if (p_base + cm3 < np) store_tmp(smem.pairs[p_base + cm3], nh, c[pt].v[7]);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_nemochonk_moe_w2_mxfp4_p128_mxf4(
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
    __shared__ NcMoeW2Mxf4P128Smem mxf4_smem;
    uint32_t wi = blockIdx.y;
    uint32_t tile_col0 = blockIdx.x * 128u;
    uint32_t np = work[wi * 4u + 2u];
    if (np == 0u) return;
    uint32_t slot = work[wi * 4u + 0u];
    uint32_t p0 = work[wi * 4u + 1u];
    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint8_t* mid4 = mid_buf;
    const uint8_t* mid_sc = mid_buf + mid_sc_off;
    if (hdr->_reserved[0] == 1u) {
        nc_moe_w2_neuron_major_mxf4_p128<false>(tmp, mid4, mid_sc, slab, hdr, pairs + p0, tile_col0, p0, np, hidden, inter, mxf4_smem);
    } else {
        nc_moe_w2_row_major_mxf4_p128<false>(tmp, mid4, mid_sc, slab, hdr, pairs + p0, tile_col0, p0, np, hidden, inter, mxf4_smem);
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_nemochonk_moe_w2_mxfp4_p128_mxf4_bf16tmp(
    uint16_t* __restrict__ tmp,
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
    __shared__ NcMoeW2Mxf4P128Smem mxf4_smem;
    uint32_t wi = blockIdx.y;
    uint32_t tile_col0 = blockIdx.x * 128u;
    uint32_t np = work[wi * 4u + 2u];
    if (np == 0u) return;
    uint32_t slot = work[wi * 4u + 0u];
    uint32_t p0 = work[wi * 4u + 1u];
    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint8_t* mid4 = mid_buf;
    const uint8_t* mid_sc = mid_buf + mid_sc_off;
    if (hdr->_reserved[0] == 1u) {
        nc_moe_w2_neuron_major_mxf4_p128<true>(tmp, mid4, mid_sc, slab, hdr, pairs + p0, tile_col0, p0, np, hidden, inter, mxf4_smem);
    } else {
        nc_moe_w2_row_major_mxf4_p128<true>(tmp, mid4, mid_sc, slab, hdr, pairs + p0, tile_col0, p0, np, hidden, inter, mxf4_smem);
    }
}

#endif // sm_120a / sm_121a native kind::mxf8f6f4 / kind::mxf4 MoE

// ===========================================================================
// Wave 10L-2: Q4_CERT v2 (Block-64 Greedy + Exact Top-1 Rescore + Cauchy-Schwarz ||e||_2)
//             + Zero-VRAM MTP Draft Q4-32K Argmax Reuse
// ===========================================================================

__device__ __forceinline__ uint32_t lmhead_float_to_ordered_u32(float f) {
    uint32_t bits = __float_as_uint(f);
    uint32_t mask = (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return bits ^ mask;
}

__device__ __forceinline__ float lmhead_ordered_u32_to_float(uint32_t o) {
    uint32_t mask = (o & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return __uint_as_float(o ^ mask);
}

// Buffer layout of `best_lb_buf` (`256 + 16*64*16 + 16*8192*2 = 278,784` bytes):
//   [0..128)        uint64_t best_q4_packed[16]  ((ordered_u32(q_dot) << 32) | v)
//   [128..256)      float2   row_x_norms[16]     (x_l2 * 1.001f, x_bf16_err_l2 * 1.001f)
//   [256..320)      float    z_best_exact[16]    (top-1 exact FP8 logit - eps)
//   [320..384)      uint32_t best_top1_id[16]    (or [320..324) done_cnt during draft_argmax)
//   [384..8576)     float    x_bf16_sum[16*128]  (per-block-64 sum of converted BF16 x)
//   [16640..278784) uint16_t x_bf16[16*8192]     (pre-converted BF16 activations)

// Packs FP8 E4M3FN `lm_head [n_rows, k_cols]` + `row_scale[n_rows]` into unsigned 4-bit block-64
// sidecar:
//   - `q4_w [n_rows, k_cols/2]`: per 128-elem block pair `(b_even, b_odd)`, stores 4x `uint4`
//     (one 16B `st_ld_l2_evict_u4` per MMA lane `tid=0..3`): `.x,.y` = `b_even[tid*16..+16]`,
//     `.z,.w` = `b_odd[tid*16..+16]`.
//   - `q4_meta [n_rows, k_cols/64]`: packed `(half zero_rd, half scale_ru)` per 64-elem block.
//   - `q4_row_norms [n_rows]`: `float2(err_l2_v, w_l2_v)` with exact Cauchy-Schwarz residual L2 norm
//     `||w - w_hat||_2 * 1.002f + 1e-6f` and quantized weight norm `||w_hat||_2 * 1.002f + 1e-6f`.
// Grid: (ceil(n_rows / 8), 1, 1), Block: 256 (1 warp per vocab row, deterministic zero-atomic!).
extern "C" __global__ void smalltide_lmhead_q4_pack(
    uint8_t* __restrict__ q4_w,
    uint32_t* __restrict__ q4_meta,
    float2* __restrict__ q4_row_norms,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scale,
    uint32_t n_rows,
    uint32_t k_cols
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t v = blockIdx.x * 8u + warp;
    if (v >= n_rows) return;

    uint32_t n_blocks64 = k_cols >> 6;
    uint32_t n_pairs = k_cols >> 7;
    uint32_t k_half = k_cols >> 1;
    uint32_t tid = lane >> 3;        // 0..3 -> which 16-elem slice within a 64-elem block
    uint32_t sub = lane & 7u;        // 0..7 -> which pair of elems within the 16-elem slice

    float sc = (row_scale != nullptr) ? __ldg(row_scale + v) : 1.0f;
    const uint8_t* w_row = w_fp8 + static_cast<size_t>(v) * k_cols;
    uint8_t* q_row = q4_w + static_cast<size_t>(v) * k_half;
    uint32_t* m_row = q4_meta + static_cast<size_t>(v) * n_blocks64;

    float e2_acc = 0.0f;
    float w2_acc = 0.0f;
    bool row_nf = !isfinite(sc);

    auto pack_block64 = [&](uint32_t b, uint8_t* dst_pair_base, uint32_t byte_off_in_tid) {
        uint32_t col = (b << 6) + (lane << 1);
        uint16_t pk16 = *reinterpret_cast<const uint16_t*>(w_row + col);
        float4 wf = decode_fp8x4(static_cast<uint32_t>(pk16));
        float w0 = wf.x * sc;
        float w1 = wf.y * sc;

        bool nf = (!isfinite(w0) || !isfinite(w1));
        bool any_nf = (__ballot_sync(0xFFFFFFFFu, nf) != 0u);

        float w_min = wave32_min(fminf(w0, w1));
        float w_max = wave32_max(fmaxf(w0, w1));

        uint8_t packed1 = 0u;
        half zero_h = __float2half_rn(0.0f);
        half scale_h = __float2half_rn(INFINITY);
        bool block_ok = false;

        if (!any_nf) {
            zero_h = __float2half_rd(w_min);
            float zero_f = __half2float(zero_h);
            if (isfinite(zero_f)) {
                float span = __fsub_ru(w_max, zero_f);
                if (span <= 0.0f) {
                    scale_h = __float2half_rn(0.0f);
                    packed1 = 0u;
                    float e0 = w0 - zero_f;
                    float e1 = w1 - zero_f;
                    e2_acc = fmaf(e0, e0, fmaf(e1, e1, e2_acc));
                    w2_acc = fmaf(zero_f, zero_f, fmaf(zero_f, zero_f, w2_acc));
                    block_ok = true;
                } else {
                    float scale_raw = __fdiv_ru(span, 15.0f);
                    scale_h = __float2half_ru(scale_raw);
                    float scale_f = __half2float(scale_h);
                    if (isfinite(scale_f) && scale_f > 0.0f) {
                        auto quant = [&](float w) -> uint32_t {
                            int q = __float2int_rn(__fdiv_rn(__fsub_rn(w, zero_f), scale_f));
                            if (q < 0) q = 0;
                            if (q > 15) q = 15;
                            return static_cast<uint32_t>(q);
                        };
                        uint32_t q0 = quant(w0);
                        uint32_t q1 = quant(w1);
                        packed1 = static_cast<uint8_t>(q0 | (q1 << 4));
                        float wh0 = fmaf(scale_f, static_cast<float>(q0), zero_f);
                        float wh1 = fmaf(scale_f, static_cast<float>(q1), zero_f);
                        float e0 = w0 - wh0;
                        float e1 = w1 - wh1;
                        e2_acc = fmaf(e0, e0, fmaf(e1, e1, e2_acc));
                        w2_acc = fmaf(wh0, wh0, fmaf(wh1, wh1, w2_acc));
                        block_ok = true;
                    } else {
                        scale_h = __float2half_rn(INFINITY);
                    }
                }
            }
        }
        if (!block_ok) {
            row_nf = true;
        }
        // Interleave into `tid`'s 16B chunk: bytes [0..7] = b_even, bytes [8..15] = b_odd.
        dst_pair_base[(tid << 4) + byte_off_in_tid + sub] = packed1;
        if (lane == 0u) {
            uint32_t z_bits = static_cast<uint32_t>(__half_as_ushort(zero_h));
            uint32_t s_bits = static_cast<uint32_t>(__half_as_ushort(scale_h));
            m_row[b] = z_bits | (s_bits << 16);
        }
    };

    for (uint32_t p = 0u; p < n_pairs; ++p) {
        uint8_t* dst_pair = q_row + (p << 6);
        pack_block64(p << 1, dst_pair, 0u);
        pack_block64((p << 1) + 1u, dst_pair, 8u);
    }

    float e2_sum = wave32_sum(e2_acc);
    float w2_sum = wave32_sum(w2_acc);
    bool any_row_nf = (__ballot_sync(0xFFFFFFFFu, row_nf) != 0u);
    if (lane == 0u) {
        if (any_row_nf || !isfinite(e2_sum) || !isfinite(w2_sum)) {
            q4_row_norms[v] = make_float2(INFINITY, INFINITY);
        } else {
            float err_l2 = fmaf(sqrtf(fmaxf(e2_sum, 0.0f)), 1.002f, 1.0e-6f);
            float w_l2 = fmaf(sqrtf(fmaxf(w2_sum, 0.0f)), 1.002f, 1.0e-6f);
            q4_row_norms[v] = make_float2(err_l2, w_l2);
        }
    }
}

// Bit-exact conversion of 1 byte (2 unsigned 4-bit nibbles 0..15) -> BF16x2 `(low_nibble, high_nibble)`.
// Uses exact BF16 representation `128.0 + q` (`0x4300 | q`) minus `128.0` in 2 ALU ops!
__device__ __forceinline__ uint32_t lmhead_decode_q4x2_bf16x2_bits(uint32_t byte) {
    const uint32_t k128_u = 0x43004300u; // bf162(128.0f, 128.0f)
    uint32_t m = ((byte & 0x0Fu) | ((byte & 0xF0u) << 12)) | k128_u;
    __nv_bfloat162 v = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&m),
                               *reinterpret_cast<const __nv_bfloat162*>(&k128_u));
    return *reinterpret_cast<const uint32_t*>(&v);
}

// Initializes `best_q4_packed[0..m_rows]`, `cand_count[0..m_rows]`, `done_cnt`, writes
// pre-converted `x_bf16[m_rows, k_cols]` (byte offset 16640), per-block-64 `x_bf16_sum`
// (byte offset 384), and per-row `row_x_norms = float2(x_l2, x_bf16_err_l2)` (byte offset 128).
// Grid: (1, m_rows, 1), Block: 256 (8 warps/row, zero atomics!).
extern "C" __global__ void smalltide_lmhead_q4_init(
    uint32_t* __restrict__ best_lb_buf,
    uint32_t* __restrict__ cand_count,
    const float* __restrict__ x,
    uint32_t m_rows,
    uint32_t k_cols
) {
    uint32_t r = blockIdx.y;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n_blocks64 = k_cols >> 6;
    uint32_t n_pairs = k_cols >> 7;
    st_pdl_wait();

    if (threadIdx.x == 0u) {
        reinterpret_cast<unsigned long long*>(best_lb_buf)[r] = 0ULL;
        cand_count[r] = 0u;
        if (r == 0u) {
            best_lb_buf[80u] = 0u; // done_cnt for draft_argmax
        }
    }

    const float4* xv_row = reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * k_cols);
    uint2* xb_row = reinterpret_cast<uint2*>(best_lb_buf + 4160u) + static_cast<size_t>(r) * (k_cols >> 2);
    float* xsum_row = reinterpret_cast<float*>(best_lb_buf + 96u) + static_cast<size_t>(r) * n_blocks64;

    float x2_acc = 0.0f;
    float xe2_acc = 0.0f;

    for (uint32_t p = warp; p < n_pairs; p += 8u) {
        uint32_t base4 = p << 5; // 128 / 4 = 32 float4 per pair
        float4 xf = __ldg(xv_row + base4 + lane);
        __nv_bfloat162 b01 = __floats2bfloat162_rn(xf.x, xf.y);
        __nv_bfloat162 b23 = __floats2bfloat162_rn(xf.z, xf.w);
        xb_row[base4 + lane] = make_uint2(
            *reinterpret_cast<const uint32_t*>(&b01),
            *reinterpret_cast<const uint32_t*>(&b23)
        );

        float2 f01 = __bfloat1622float2(b01);
        float2 f23 = __bfloat1622float2(b23);
        float bs = (f01.x + f01.y) + (f23.x + f23.y);
        // Half-warp reduction: lanes 0..15 sum b_even, lanes 16..31 sum b_odd.
        bs += __shfl_xor_sync(0xFFFFFFFFu, bs, 8);
        bs += __shfl_xor_sync(0xFFFFFFFFu, bs, 4);
        bs += __shfl_xor_sync(0xFFFFFFFFu, bs, 2);
        bs += __shfl_xor_sync(0xFFFFFFFFu, bs, 1);
        if (lane == 0u) {
            xsum_row[p << 1] = bs;
        } else if (lane == 16u) {
            xsum_row[(p << 1) + 1u] = bs;
        }

        x2_acc = fmaf(xf.x, xf.x, fmaf(xf.y, xf.y, fmaf(xf.z, xf.z, fmaf(xf.w, xf.w, x2_acc))));
        float e0 = xf.x - f01.x;
        float e1 = xf.y - f01.y;
        float e2 = xf.z - f23.x;
        float e3 = xf.w - f23.y;
        xe2_acc = fmaf(e0, e0, fmaf(e1, e1, fmaf(e2, e2, fmaf(e3, e3, xe2_acc))));
    }

    float wx2 = wave32_sum(x2_acc);
    float wxe2 = wave32_sum(xe2_acc);
    __shared__ float sm_x2[8];
    __shared__ float sm_xe2[8];
    if (lane == 0u) {
        sm_x2[warp] = wx2;
        sm_xe2[warp] = wxe2;
    }
    __syncthreads();
    if (warp == 0u) {
        float t_x2 = (lane < 8u) ? sm_x2[lane] : 0.0f;
        float t_xe2 = (lane < 8u) ? sm_xe2[lane] : 0.0f;
        t_x2 = wave32_sum(t_x2);
        t_xe2 = wave32_sum(t_xe2);
        if (lane == 0u) {
            float x_l2 = sqrtf(fmaxf(t_x2, 0.0f)) * 1.001f;
            float xe_l2 = sqrtf(fmaxf(t_xe2, 0.0f)) * 1.001f;
            reinterpret_cast<float2*>(best_lb_buf + 32u)[r] = make_float2(x_l2, xe_l2);
        }
    }
}

// Tensor Core (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`) Q4 block-64 certified screener!
// Reads pre-converted `x_bf16`, per-block-64 `x_bf16_sum`, L1-broadcast `__ldg(q4_meta)` (`uint2` per
// block pair), and 3-ahead `st_ld_l2_evict_u4` `q4_w`. ZERO per-block error math in the K-loop!
// Applies exact Cauchy-Schwarz row bound `err = ||e_v||_2 * ||x||_2 + ||w_hat||_2 * ||x - x_bf16||_2`
// once per vocab row and tracks `best_q4_packed[r] = max((ordered_u32(q_dot) << 32) | v)` via atomicMax.
// Grid: (min(ceil(n_rows / 32), 2048), 1, 1), Block: 128 (4 warps/block), 0 SMEM!
template <bool ROWS_GT8, bool WRITE_UB>
__device__ __forceinline__ void lmhead_q4_screen_b64_body(
    float* __restrict__ cert_ub,
    uint32_t* __restrict__ best_lb_buf,
    const uint8_t* __restrict__ q4_w,
    const uint32_t* __restrict__ q4_meta,
    const float2* __restrict__ q4_row_norms,
    uint32_t m_rows,
    uint32_t n_rows,
    uint32_t k_cols
) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t l = threadIdx.x & 31u;
    const uint32_t g = l >> 2;
    const uint32_t tid = l & 3u;
    const uint32_t n_blocks64 = k_cols >> 6;
    const uint32_t n_pairs = k_cols >> 7;
    const uint32_t k_half = k_cols >> 1;
    const uint32_t warp_stride_v = gridDim.x * 32u;

    const bool oka = (g < m_rows);
    const bool okb = ROWS_GT8 && ((g + 8u) < m_rows);
    const uint32_t k_u4_row = k_cols >> 3;
    const uint4* xr0_u4 = reinterpret_cast<const uint4*>(best_lb_buf + 4160u)
                        + static_cast<size_t>(oka ? g : 0u) * k_u4_row;
    const float2* row_x_norms = reinterpret_cast<const float2*>(best_lb_buf + 32u);

    float best_q_lo = -INFINITY, best_q_hi = -INFINITY;
    uint32_t best_v_lo = 0u, best_v_hi = 0u;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    st_pdl_wait();

    for (uint32_t v0 = (blockIdx.x * 4u + warp) * 8u; v0 < n_rows; v0 += warp_stride_v) {
        uint32_t nl = v0 + g;
        bool blo = nl < n_rows;
        uint32_t c0 = v0 + tid * 2u;
        uint32_t c1 = c0 + 1u;
        bool bc0 = c0 < n_rows;
        bool bc1 = c1 < n_rows;

        const uint8_t* wlo = q4_w + static_cast<size_t>(blo ? nl : 0u) * k_half;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        bool nf0 = false, nf1 = false;

        auto run_pair_b64 = [&](uint32_t p, const uint4& w0) {
            uint32_t x_base_e = (p << 4) + (tid << 1); // 128/8=16 uint4/pair, 16/8=2 uint4/tid/block64
            const uint2* m0_row = reinterpret_cast<const uint2*>(q4_meta + static_cast<size_t>(bc0 ? c0 : 0u) * n_blocks64);
            const uint2* m1_row = reinterpret_cast<const uint2*>(q4_meta + static_cast<size_t>(bc1 ? c1 : 0u) * n_blocks64);
            uint2 meta0 = bc0 ? __ldg(m0_row + p) : make_uint2(0u, 0u);
            uint2 meta1 = bc1 ? __ldg(m1_row + p) : make_uint2(0u, 0u);
            const uint4* xr1_u4 = reinterpret_cast<const uint4*>(best_lb_buf + 4160u)
                                + static_cast<size_t>(okb ? (g + 8u) : 0u) * k_u4_row;

            // --- Even Block-64 (`w0.x, w0.y`) ---
            float bd0 = 0.0f, bd1 = 0.0f, bd2 = 0.0f, bd3 = 0.0f;
            {
                uint4 xa = oka ? __ldg(xr0_u4 + x_base_e + 0u) : zero4;
                if constexpr (ROWS_GT8) {
                    uint4 xb = okb ? __ldg(xr1_u4 + x_base_e + 0u) : zero4;
                    st_mma_m16n8k16_bf16(bd0, bd1, bd2, bd3, xa.x, xb.x, xa.y, xb.y,
                        lmhead_decode_q4x2_bf16x2_bits(w0.x & 0xFFu),
                        lmhead_decode_q4x2_bf16x2_bits((w0.x >> 8) & 0xFFu), bd0, bd1, bd2, bd3);
                    st_mma_m16n8k16_bf16(bd0, bd1, bd2, bd3, xa.z, xb.z, xa.w, xb.w,
                        lmhead_decode_q4x2_bf16x2_bits((w0.x >> 16) & 0xFFu),
                        lmhead_decode_q4x2_bf16x2_bits(w0.x >> 24), bd0, bd1, bd2, bd3);
                    xa = oka ? __ldg(xr0_u4 + x_base_e + 1u) : zero4;
                    xb = okb ? __ldg(xr1_u4 + x_base_e + 1u) : zero4;
                    st_mma_m16n8k16_bf16(bd0, bd1, bd2, bd3, xa.x, xb.x, xa.y, xb.y,
                        lmhead_decode_q4x2_bf16x2_bits(w0.y & 0xFFu),
                        lmhead_decode_q4x2_bf16x2_bits((w0.y >> 8) & 0xFFu), bd0, bd1, bd2, bd3);
                    st_mma_m16n8k16_bf16(bd0, bd1, bd2, bd3, xa.z, xb.z, xa.w, xb.w,
                        lmhead_decode_q4x2_bf16x2_bits((w0.y >> 16) & 0xFFu),
                        lmhead_decode_q4x2_bf16x2_bits(w0.y >> 24), bd0, bd1, bd2, bd3);
                } else {
                    st_mma_m16n8k16_bf16(bd0, bd1, bd2, bd3, xa.x, 0u, xa.y, 0u,
                        lmhead_decode_q4x2_bf16x2_bits(w0.x & 0xFFu),
                        lmhead_decode_q4x2_bf16x2_bits((w0.x >> 8) & 0xFFu), bd0, bd1, bd2, bd3);
                    st_mma_m16n8k16_bf16(bd0, bd1, bd2, bd3, xa.z, 0u, xa.w, 0u,
                        lmhead_decode_q4x2_bf16x2_bits((w0.x >> 16) & 0xFFu),
                        lmhead_decode_q4x2_bf16x2_bits(w0.x >> 24), bd0, bd1, bd2, bd3);
                    xa = oka ? __ldg(xr0_u4 + x_base_e + 1u) : zero4;
                    st_mma_m16n8k16_bf16(bd0, bd1, bd2, bd3, xa.x, 0u, xa.y, 0u,
                        lmhead_decode_q4x2_bf16x2_bits(w0.y & 0xFFu),
                        lmhead_decode_q4x2_bf16x2_bits((w0.y >> 8) & 0xFFu), bd0, bd1, bd2, bd3);
                    st_mma_m16n8k16_bf16(bd0, bd1, bd2, bd3, xa.z, 0u, xa.w, 0u,
                        lmhead_decode_q4x2_bf16x2_bits((w0.y >> 16) & 0xFFu),
                        lmhead_decode_q4x2_bf16x2_bits(w0.y >> 24), bd0, bd1, bd2, bd3);
                }
            }
            float z0e = __half2float(__ushort_as_half(static_cast<uint16_t>(meta0.x & 0xFFFFu)));
            float s0e = __half2float(__ushort_as_half(static_cast<uint16_t>(meta0.x >> 16)));
            float z1e = __half2float(__ushort_as_half(static_cast<uint16_t>(meta1.x & 0xFFFFu)));
            float s1e = __half2float(__ushort_as_half(static_cast<uint16_t>(meta1.x >> 16)));
            if (bc0 && (!isfinite(z0e) || !isfinite(s0e))) nf0 = true;
            if (bc1 && (!isfinite(z1e) || !isfinite(s1e))) nf1 = true;

            const float2* xs_base = reinterpret_cast<const float2*>(best_lb_buf + 96u);
            float2 xs0 = oka ? __ldg(xs_base + static_cast<size_t>(g) * n_pairs + p) : make_float2(0.0f, 0.0f);
            float2 xs1 = okb ? __ldg(xs_base + static_cast<size_t>(g + 8u) * n_pairs + p) : make_float2(0.0f, 0.0f);
            if (oka) {
                d0 = fmaf(s0e, bd0, fmaf(z0e, xs0.x, d0));
                d1 = fmaf(s1e, bd1, fmaf(z1e, xs0.x, d1));
            }
            if constexpr (ROWS_GT8) {
                if (okb) {
                    d2 = fmaf(s0e, bd2, fmaf(z0e, xs1.x, d2));
                    d3 = fmaf(s1e, bd3, fmaf(z1e, xs1.x, d3));
                }
            }

            // --- Odd Block-64 (`w0.z, w0.w`) ---
            bd0 = 0.0f; bd1 = 0.0f; bd2 = 0.0f; bd3 = 0.0f;
            uint32_t x_base_o = x_base_e + 8u;
            {
                uint4 xa = oka ? __ldg(xr0_u4 + x_base_o + 0u) : zero4;
                if constexpr (ROWS_GT8) {
                    uint4 xb = okb ? __ldg(xr1_u4 + x_base_o + 0u) : zero4;
                    st_mma_m16n8k16_bf16(bd0, bd1, bd2, bd3, xa.x, xb.x, xa.y, xb.y,
                        lmhead_decode_q4x2_bf16x2_bits(w0.z & 0xFFu),
                        lmhead_decode_q4x2_bf16x2_bits((w0.z >> 8) & 0xFFu), bd0, bd1, bd2, bd3);
                    st_mma_m16n8k16_bf16(bd0, bd1, bd2, bd3, xa.z, xb.z, xa.w, xb.w,
                        lmhead_decode_q4x2_bf16x2_bits((w0.z >> 16) & 0xFFu),
                        lmhead_decode_q4x2_bf16x2_bits(w0.z >> 24), bd0, bd1, bd2, bd3);
                    xa = oka ? __ldg(xr0_u4 + x_base_o + 1u) : zero4;
                    xb = okb ? __ldg(xr1_u4 + x_base_o + 1u) : zero4;
                    st_mma_m16n8k16_bf16(bd0, bd1, bd2, bd3, xa.x, xb.x, xa.y, xb.y,
                        lmhead_decode_q4x2_bf16x2_bits(w0.w & 0xFFu),
                        lmhead_decode_q4x2_bf16x2_bits((w0.w >> 8) & 0xFFu), bd0, bd1, bd2, bd3);
                    st_mma_m16n8k16_bf16(bd0, bd1, bd2, bd3, xa.z, xb.z, xa.w, xb.w,
                        lmhead_decode_q4x2_bf16x2_bits((w0.w >> 16) & 0xFFu),
                        lmhead_decode_q4x2_bf16x2_bits(w0.w >> 24), bd0, bd1, bd2, bd3);
                } else {
                    st_mma_m16n8k16_bf16(bd0, bd1, bd2, bd3, xa.x, 0u, xa.y, 0u,
                        lmhead_decode_q4x2_bf16x2_bits(w0.z & 0xFFu),
                        lmhead_decode_q4x2_bf16x2_bits((w0.z >> 8) & 0xFFu), bd0, bd1, bd2, bd3);
                    st_mma_m16n8k16_bf16(bd0, bd1, bd2, bd3, xa.z, 0u, xa.w, 0u,
                        lmhead_decode_q4x2_bf16x2_bits((w0.z >> 16) & 0xFFu),
                        lmhead_decode_q4x2_bf16x2_bits(w0.z >> 24), bd0, bd1, bd2, bd3);
                    xa = oka ? __ldg(xr0_u4 + x_base_o + 1u) : zero4;
                    st_mma_m16n8k16_bf16(bd0, bd1, bd2, bd3, xa.x, 0u, xa.y, 0u,
                        lmhead_decode_q4x2_bf16x2_bits(w0.w & 0xFFu),
                        lmhead_decode_q4x2_bf16x2_bits((w0.w >> 8) & 0xFFu), bd0, bd1, bd2, bd3);
                    st_mma_m16n8k16_bf16(bd0, bd1, bd2, bd3, xa.z, 0u, xa.w, 0u,
                        lmhead_decode_q4x2_bf16x2_bits((w0.w >> 16) & 0xFFu),
                        lmhead_decode_q4x2_bf16x2_bits(w0.w >> 24), bd0, bd1, bd2, bd3);
                }
            }
            float z0o = __half2float(__ushort_as_half(static_cast<uint16_t>(meta0.y & 0xFFFFu)));
            float s0o = __half2float(__ushort_as_half(static_cast<uint16_t>(meta0.y >> 16)));
            float z1o = __half2float(__ushort_as_half(static_cast<uint16_t>(meta1.y & 0xFFFFu)));
            float s1o = __half2float(__ushort_as_half(static_cast<uint16_t>(meta1.y >> 16)));
            if (bc0 && (!isfinite(z0o) || !isfinite(s0o))) nf0 = true;
            if (bc1 && (!isfinite(z1o) || !isfinite(s1o))) nf1 = true;

            if (oka) {
                d0 = fmaf(s0o, bd0, fmaf(z0o, xs0.y, d0));
                d1 = fmaf(s1o, bd1, fmaf(z1o, xs0.y, d1));
            }
            if constexpr (ROWS_GT8) {
                if (okb) {
                    d2 = fmaf(s0o, bd2, fmaf(z0o, xs1.y, d2));
                    d3 = fmaf(s1o, bd3, fmaf(z1o, xs1.y, d3));
                }
            }
        };

        // Blackwell 256-bit EFL2 path when `q4_w` is 32B aligned and `n_pairs` is even:
        // Across tid=0..3, 4 x st_ld_efl2_256 loads 128B = 2 full block-64 pairs (`p`, `p+1`).
        // Exact 4-lane shuffle remaps `(tid*32B)` -> `(pair p @ tid*16B, pair p+1 @ tid*16B)`:
        //   src_p0 = (g << 2) | (tid >> 1), src_p1 = src_p0 | 2, select `lo` if !(tid&1) else `hi`.
        auto shfl_pair_exact = [&](const uint4& a, const uint4& b, uint32_t src_lane) -> uint4 {
            bool odd_t = (tid & 1u) != 0u;
            uint4 out;
            uint32_t ax = __shfl_sync(0xFFFFFFFFu, a.x, src_lane);
            uint32_t bx = __shfl_sync(0xFFFFFFFFu, b.x, src_lane);
            out.x = odd_t ? bx : ax;
            uint32_t ay = __shfl_sync(0xFFFFFFFFu, a.y, src_lane);
            uint32_t by = __shfl_sync(0xFFFFFFFFu, b.y, src_lane);
            out.y = odd_t ? by : ay;
            uint32_t az = __shfl_sync(0xFFFFFFFFu, a.z, src_lane);
            uint32_t bz = __shfl_sync(0xFFFFFFFFu, b.z, src_lane);
            out.z = odd_t ? bz : az;
            uint32_t aw = __shfl_sync(0xFFFFFFFFu, a.w, src_lane);
            uint32_t bw = __shfl_sync(0xFFFFFFFFu, b.w, src_lane);
            out.w = odd_t ? bw : aw;
            return out;
        };
        if (((reinterpret_cast<uintptr_t>(q4_w) & 31u) == 0u) && ((k_half & 31u) == 0u) && ((n_pairs & 1u) == 0u)) {
            uint32_t g4 = l & ~3u;
            uint32_t s0 = g4 | (tid >> 1);
            uint32_t s1 = s0 | 2u;
            // 2-deep software-pipelined 256-bit EFL2: overlap next pair-bundle DRAM load
            // (`p + 2`, 128B full line) with `run_pair_b64(p)` + `run_pair_b64(p + 1)`.
            uint4 w_l = zero4, w_h = zero4;
            if (blo && 0u < n_pairs) {
                st_ld_efl2_256(wlo + tid * 32u, w_l, w_h);
            }
            #pragma unroll 1
            for (uint32_t p = 0u; p < n_pairs; p += 2u) {
                uint4 wp0 = shfl_pair_exact(w_l, w_h, s0);
                uint4 wp1 = shfl_pair_exact(w_l, w_h, s1);
                uint32_t pn = p + 2u;
                if (blo && pn < n_pairs) {
                    st_ld_efl2_256(wlo + pn * 64u + tid * 32u, w_l, w_h);
                }
                run_pair_b64(p + 0u, wp0);
                run_pair_b64(p + 1u, wp1);
            }
        } else {
            // 1-ahead `L2::evict_first` prefetch of 16B Q4 chunks (each 16B = 1 block pair across tid=0..3).
            uint4 w0 = (blo && 0u < n_pairs) ? st_ld_l2_evict_u4(reinterpret_cast<const uint4*>(wlo + 0u * 64u + tid * 16u)) : zero4;
            #pragma unroll 1
            for (uint32_t p = 0u; p < n_pairs; ++p) {
                run_pair_b64(p, w0);
                uint32_t p1 = p + 1u;
                if (blo && p1 < n_pairs) {
                    w0 = st_ld_l2_evict_u4(reinterpret_cast<const uint4*>(wlo + p1 * 64u + tid * 16u));
                }
            }
        }

        if constexpr (WRITE_UB) {
            float2 rn0 = bc0 ? __ldg(q4_row_norms + c0) : make_float2(INFINITY, INFINITY);
            float2 rn1 = bc1 ? __ldg(q4_row_norms + c1) : make_float2(INFINITY, INFINITY);
            if (oka) {
                float2 xn0 = __ldg(row_x_norms + g);
                float* yr = cert_ub + static_cast<size_t>(g) * n_rows;
                if (bc0) {
                    float err0 = fmaf(rn0.x, xn0.x, fmaf(rn0.y, xn0.y, fmaf(1.0e-5f * rn0.y, xn0.x, 1.0e-4f)));
                    if (nf0 || !isfinite(d0) || !isfinite(err0)) {
                        yr[c0] = INFINITY;
                    } else {
                        yr[c0] = d0 + err0;
                        if (d0 > best_q_lo || (d0 == best_q_lo && c0 > best_v_lo)) { best_q_lo = d0; best_v_lo = c0; }
                    }
                }
                if (bc1) {
                    float err1 = fmaf(rn1.x, xn0.x, fmaf(rn1.y, xn0.y, fmaf(1.0e-5f * rn1.y, xn0.x, 1.0e-4f)));
                    if (nf1 || !isfinite(d1) || !isfinite(err1)) {
                        yr[c1] = INFINITY;
                    } else {
                        yr[c1] = d1 + err1;
                        if (d1 > best_q_lo || (d1 == best_q_lo && c1 > best_v_lo)) { best_q_lo = d1; best_v_lo = c1; }
                    }
                }
            }
            if constexpr (ROWS_GT8) {
                if (okb) {
                    float2 xn1 = __ldg(row_x_norms + g + 8u);
                    float* yr = cert_ub + static_cast<size_t>(g + 8u) * n_rows;
                    if (bc0) {
                        float err2 = fmaf(rn0.x, xn1.x, fmaf(rn0.y, xn1.y, fmaf(1.0e-5f * rn0.y, xn1.x, 1.0e-4f)));
                        if (nf0 || !isfinite(d2) || !isfinite(err2)) {
                            yr[c0] = INFINITY;
                        } else {
                            yr[c0] = d2 + err2;
                            if (d2 > best_q_hi || (d2 == best_q_hi && c0 > best_v_hi)) { best_q_hi = d2; best_v_hi = c0; }
                        }
                    }
                    if (bc1) {
                        float err3 = fmaf(rn1.x, xn1.x, fmaf(rn1.y, xn1.y, fmaf(1.0e-5f * rn1.y, xn1.x, 1.0e-4f)));
                        if (nf1 || !isfinite(d3) || !isfinite(err3)) {
                            yr[c1] = INFINITY;
                        } else {
                            yr[c1] = d3 + err3;
                            if (d3 > best_q_hi || (d3 == best_q_hi && c1 > best_v_hi)) { best_q_hi = d3; best_v_hi = c1; }
                        }
                    }
                }
            }
        } else {
            if (oka) {
                if (bc0 && !nf0 && isfinite(d0) && (d0 > best_q_lo || (d0 == best_q_lo && c0 > best_v_lo))) {
                    best_q_lo = d0; best_v_lo = c0;
                }
                if (bc1 && !nf1 && isfinite(d1) && (d1 > best_q_lo || (d1 == best_q_lo && c1 > best_v_lo))) {
                    best_q_lo = d1; best_v_lo = c1;
                }
            }
        }
    }

    // Reduce per-warp `(best_q, best_v)` across `tid = 0..3` (full-warp mask, zero SMEM, zero deadlock!).
    unsigned long long* best_packed = reinterpret_cast<unsigned long long*>(best_lb_buf);
    {
        float bq = best_q_lo;
        uint32_t bv = best_v_lo;
        float oq = __shfl_xor_sync(0xFFFFFFFFu, bq, 2);
        uint32_t ov = __shfl_xor_sync(0xFFFFFFFFu, bv, 2);
        if (oq > bq || (oq == bq && ov > bv)) { bq = oq; bv = ov; }
        oq = __shfl_xor_sync(0xFFFFFFFFu, bq, 1);
        ov = __shfl_xor_sync(0xFFFFFFFFu, bv, 1);
        if (oq > bq || (oq == bq && ov > bv)) { bq = oq; bv = ov; }
        if (oka && tid == 0u && isfinite(bq)) {
            unsigned long long pk = (static_cast<unsigned long long>(lmhead_float_to_ordered_u32(bq)) << 32)
                                  | static_cast<unsigned long long>(bv);
            atomicMax(&best_packed[g], pk);
        }
    }
    if constexpr (ROWS_GT8) {
        float bq = best_q_hi;
        uint32_t bv = best_v_hi;
        float oq = __shfl_xor_sync(0xFFFFFFFFu, bq, 2);
        uint32_t ov = __shfl_xor_sync(0xFFFFFFFFu, bv, 2);
        if (oq > bq || (oq == bq && ov > bv)) { bq = oq; bv = ov; }
        oq = __shfl_xor_sync(0xFFFFFFFFu, bq, 1);
        ov = __shfl_xor_sync(0xFFFFFFFFu, bv, 1);
        if (oq > bq || (oq == bq && ov > bv)) { bq = oq; bv = ov; }
        if (okb && tid == 0u && isfinite(bq)) {
            unsigned long long pk = (static_cast<unsigned long long>(lmhead_float_to_ordered_u32(bq)) << 32)
                                  | static_cast<unsigned long long>(bv);
            atomicMax(&best_packed[g + 8u], pk);
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 6) void smalltide_lmhead_q4_screen_r1(
    float* __restrict__ cert_ub, uint32_t* __restrict__ best_lb_bits,
    const uint8_t* __restrict__ q4_w, const uint32_t* __restrict__ q4_meta,
    const float2* __restrict__ q4_row_norms, uint32_t m_rows, uint32_t n_rows, uint32_t k_cols
) {
    lmhead_q4_screen_b64_body<false, true>(cert_ub, best_lb_bits, q4_w, q4_meta, q4_row_norms, m_rows, n_rows, k_cols);
}

extern "C" __global__ __launch_bounds__(128, 6) void smalltide_lmhead_q4_screen_r4(
    float* __restrict__ cert_ub, uint32_t* __restrict__ best_lb_bits,
    const uint8_t* __restrict__ q4_w, const uint32_t* __restrict__ q4_meta,
    const float2* __restrict__ q4_row_norms, uint32_t m_rows, uint32_t n_rows, uint32_t k_cols
) {
    lmhead_q4_screen_b64_body<false, true>(cert_ub, best_lb_bits, q4_w, q4_meta, q4_row_norms, m_rows, n_rows, k_cols);
}

extern "C" __global__ __launch_bounds__(128, 6) void smalltide_lmhead_q4_screen_r8(
    float* __restrict__ cert_ub, uint32_t* __restrict__ best_lb_bits,
    const uint8_t* __restrict__ q4_w, const uint32_t* __restrict__ q4_meta,
    const float2* __restrict__ q4_row_norms, uint32_t m_rows, uint32_t n_rows, uint32_t k_cols
) {
    lmhead_q4_screen_b64_body<false, true>(cert_ub, best_lb_bits, q4_w, q4_meta, q4_row_norms, m_rows, n_rows, k_cols);
}

extern "C" __global__ __launch_bounds__(128, 4) void smalltide_lmhead_q4_screen_r16(
    float* __restrict__ cert_ub, uint32_t* __restrict__ best_lb_bits,
    const uint8_t* __restrict__ q4_w, const uint32_t* __restrict__ q4_meta,
    const float2* __restrict__ q4_row_norms, uint32_t m_rows, uint32_t n_rows, uint32_t k_cols
) {
    lmhead_q4_screen_b64_body<true, true>(cert_ub, best_lb_bits, q4_w, q4_meta, q4_row_norms, m_rows, n_rows, k_cols);
}

// Rescores ONLY the single winning `argmax_q4[r]` FP8 row per verify row (`3 KB/row`, `< 5 us`!)
// and writes `z_best_exact[r] = z_exact - max(1e-4f, |z_exact| * 1e-5f)` into `best_lb_buf[64 + r]`.
// Grid: (m_rows, 1, 1), Block: 256 (8 warps cooperating on one row).
extern "C" __global__ void smalltide_lmhead_fp8_rescore_top1(
    uint32_t* __restrict__ best_lb_buf,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scale,
    uint32_t n_rows,
    uint32_t k_cols
) {
    uint32_t r = blockIdx.x;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    st_pdl_wait();

    unsigned long long pk = reinterpret_cast<const unsigned long long*>(best_lb_buf)[r];
    if (pk == 0ULL) {
        if (threadIdx.x == 0u) {
            reinterpret_cast<float*>(best_lb_buf + 64u)[r] = -INFINITY;
            best_lb_buf[80u + r] = 0u;
        }
        return;
    }
    uint32_t v = static_cast<uint32_t>(pk & 0xFFFFFFFFu);
    if (v >= n_rows) v = 0u;

    const float4* x_vec = reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * k_cols);
    const uint4* w_vec = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(v) * k_cols);
    uint32_t k16 = k_cols >> 4;
    float acc = 0.0f;
    for (uint32_t c = threadIdx.x; c < k16; c += blockDim.x) {
        uint4 w16 = __ldg(w_vec + c);
        uint32_t base4 = c << 2;
        float4 x0 = __ldg(x_vec + base4 + 0u);
        float4 x1 = __ldg(x_vec + base4 + 1u);
        float4 x2 = __ldg(x_vec + base4 + 2u);
        float4 x3 = __ldg(x_vec + base4 + 3u);
        float4 d0 = decode_fp8x4(w16.x);
        float4 d1 = decode_fp8x4(w16.y);
        float4 d2 = decode_fp8x4(w16.z);
        float4 d3 = decode_fp8x4(w16.w);
        acc = fmaf(d0.x, x0.x, acc); acc = fmaf(d0.y, x0.y, acc); acc = fmaf(d0.z, x0.z, acc); acc = fmaf(d0.w, x0.w, acc);
        acc = fmaf(d1.x, x1.x, acc); acc = fmaf(d1.y, x1.y, acc); acc = fmaf(d1.z, x1.z, acc); acc = fmaf(d1.w, x1.w, acc);
        acc = fmaf(d2.x, x2.x, acc); acc = fmaf(d2.y, x2.y, acc); acc = fmaf(d2.z, x2.z, acc); acc = fmaf(d2.w, x2.w, acc);
        acc = fmaf(d3.x, x3.x, acc); acc = fmaf(d3.y, x3.y, acc); acc = fmaf(d3.z, x3.z, acc); acc = fmaf(d3.w, x3.w, acc);
    }
    float wsum = wave32_sum(acc);
    __shared__ float sm[8];
    if (lane == 0u) sm[warp] = wsum;
    __syncthreads();
    if (warp == 0u) {
        float val = (lane < 8u) ? sm[lane] : 0.0f;
        val = wave32_sum(val);
        if (lane == 0u) {
            float sc = (row_scale != nullptr) ? __ldg(row_scale + v) : 1.0f;
            float z_exact = val * sc;
            float eps = fmaxf(1.0e-4f, fabsf(z_exact) * 1.0e-5f);
            reinterpret_cast<float*>(best_lb_buf + 64u)[r] = z_exact - eps;
            best_lb_buf[80u + r] = v;
        }
    }
}

// Reuses the leading `draft_vocab` rows of `LmHeadQ4Cert`'s Q4 sidecar (+0 B extra VRAM!) to compute
// greedy MTP draft argmax (`rows = 1..8`, `n_rows = draft_vocab`). Zero `ub` write, zero `row_norms`
// read, zero `collect_cands`, zero `fp8_rescore`! The last finishing CTA extracts `out_ids[0..m_rows]`.
// Grid: (min(ceil(n_rows / 32), 2048), 1, 1), Block: 128 (4 warps/block), 0 SMEM!
extern "C" __global__ __launch_bounds__(128, 6) void smalltide_lmhead_q4_draft_argmax(
    uint32_t* __restrict__ out_ids,
    uint32_t* __restrict__ best_lb_buf,
    const uint8_t* __restrict__ q4_w,
    const uint32_t* __restrict__ q4_meta,
    uint32_t m_rows,
    uint32_t n_rows,
    uint32_t k_cols
) {
    lmhead_q4_screen_b64_body<false, false>(nullptr, best_lb_buf, q4_w, q4_meta, nullptr, m_rows, n_rows, k_cols);
    __syncthreads();
    if (threadIdx.x == 0u) {
        __threadfence();
        uint32_t* done_cnt = best_lb_buf + 80u;
        uint32_t done = atomicAdd(done_cnt, 1u);
        if (done == gridDim.x - 1u) {
            unsigned long long* best_packed = reinterpret_cast<unsigned long long*>(best_lb_buf);
            for (uint32_t r = 0u; r < m_rows; ++r) {
                unsigned long long pk = atomicOr(&best_packed[r], 0ULL);
                out_ids[r] = static_cast<uint32_t>(pk & 0xFFFFFFFFu);
            }
            *done_cnt = 0u;
        }
    }
}

// Kernel 2: Scans `cert_ub[r, 0..n_rows]`, collects all `v` with `cert_ub[r, v] >= z_best_exact[r] - margin`
// (or `isnan`) into `cand_ids[r, 0..max_cand]`, and writes `-INFINITY` to all rejected entries in-place.
// Grid: (ceil(n_rows / 1024), m_rows, 1), Block: 256 (float4 vectorized).
extern "C" __global__ void smalltide_lmhead_q4_collect_cands(
    float* __restrict__ cert_ub,
    uint32_t* __restrict__ cand_ids,
    uint32_t* __restrict__ cand_count,
    const uint32_t* __restrict__ best_lb_bits,
    uint32_t n_rows,
    uint32_t max_cand,
    float margin
) {
    uint32_t r = blockIdx.y;
    st_pdl_wait();
    float z_best = reinterpret_cast<const float*>(best_lb_bits + 64u)[r];
    float cutoff = z_best - margin;
    float* row = cert_ub + static_cast<size_t>(r) * n_rows;
    uint32_t* row_cands = cand_ids + static_cast<size_t>(r) * max_cand;
    uint32_t base = blockIdx.x * 1024u + (threadIdx.x << 2);
    if ((n_rows & 3u) == 0u && base + 3u < n_rows) {
        float4* rp = reinterpret_cast<float4*>(row + base);
        float4 u = *rp;
        bool k0 = (u.x >= cutoff || isnan(u.x));
        bool k1 = (u.y >= cutoff || isnan(u.y));
        bool k2 = (u.z >= cutoff || isnan(u.z));
        bool k3 = (u.w >= cutoff || isnan(u.w));
        uint32_t cnt = (k0 ? 1u : 0u) + (k1 ? 1u : 0u) + (k2 ? 1u : 0u) + (k3 ? 1u : 0u);
        if (cnt > 0u) {
            uint32_t pos = atomicAdd(&cand_count[r], cnt);
            if (k0 && pos < max_cand) row_cands[pos++] = base + 0u;
            else if (k0) pos++;
            if (k1 && pos < max_cand) row_cands[pos++] = base + 1u;
            else if (k1) pos++;
            if (k2 && pos < max_cand) row_cands[pos++] = base + 2u;
            else if (k2) pos++;
            if (k3 && pos < max_cand) row_cands[pos++] = base + 3u;
        }
        if (cnt < 4u) {
            if (!k0) u.x = -INFINITY;
            if (!k1) u.y = -INFINITY;
            if (!k2) u.z = -INFINITY;
            if (!k3) u.w = -INFINITY;
            *rp = u;
        }
    } else {
        for (uint32_t i = 0u; i < 4u; ++i) {
            uint32_t v = base + i;
            if (v < n_rows) {
                float u = row[v];
                if (u >= cutoff || isnan(u)) {
                    uint32_t pos = atomicAdd(&cand_count[r], 1u);
                    if (pos < max_cand) row_cands[pos] = v;
                } else {
                    row[v] = -INFINITY;
                }
            }
        }
    }
}

// Kernel 3: Exact FP8 rescore of surviving non-overflowing `cand_ids[r, 0..cand_count[r]]`.
// Wave 20F-1: Rows with `cand_count[r] > max_cand` return immediately and are rescored in ONE
// single pass over `w_fp8` by `smalltide_lmhead_fp8_rescore_overflow_batch`.
// Uses 256-bit `LDG.E.EF.EFL2.LTC256B.256` streaming loads with 1-ahead prefetch while preserving
// exact 0-ULP FP32 summation order (`orig_lane = 2*(lane&15) + (lane>>4)`, butterfly `8,4,2,1,16`).
// Grid: (grid_x, m_rows, 1), Block: 128 (4 warps/block).
extern "C" __global__ void smalltide_lmhead_fp8_rescore_cands(
    float* __restrict__ logits,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scale,
    const uint32_t* __restrict__ cand_ids,
    const uint32_t* __restrict__ cand_count,
    uint32_t n_rows,
    uint32_t k_cols,
    uint32_t max_cand
) {
    uint32_t r = blockIdx.y;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    st_pdl_wait();
    uint32_t cnt = cand_count[r];
    if (cnt == 0u || cnt > max_cand) return;

    const float4* x_vec = reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * k_cols);
    const uint32_t* row_cands = cand_ids + static_cast<size_t>(r) * max_cand;
    float* out_row = logits + static_cast<size_t>(r) * n_rows;
    uint32_t stride_w = gridDim.x * 4u;
    bool use_256 = ((k_cols & 1023u) == 0u) && ((reinterpret_cast<uintptr_t>(w_fp8) & 31u) == 0u);

    if (use_256) {
        uint32_t k32 = k_cols >> 5;
        uint32_t partner = lane ^ 16u;
        bool is_odd = (lane >= 16u);
        uint32_t half_lane = lane & 15u;
        for (uint32_t idx = blockIdx.x * 4u + warp; idx < cnt; idx += stride_w) {
            uint32_t v = __ldg(row_cands + idx);
            const uint8_t* w_row = w_fp8 + static_cast<size_t>(v) * k_cols;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            uint4 w_lo, w_hi;
            st_ld_efl2_256(w_row + (lane << 5), w_lo, w_hi);
            for (uint32_t base = 0u; base < k32; base += 32u) {
                uint32_t b_next = base + 32u;
                uint4 nw_lo, nw_hi;
                if (b_next < k32) st_ld_efl2_256(w_row + ((b_next + lane) << 5), nw_lo, nw_hi);

                uint4 mine_a = is_odd ? w_hi : w_lo;
                uint4 send_b = is_odd ? w_lo : w_hi;
                uint4 c0, c1;
                c0.x = __shfl_sync(0xFFFFFFFFu, send_b.x, partner);
                c0.y = __shfl_sync(0xFFFFFFFFu, send_b.y, partner);
                c0.z = __shfl_sync(0xFFFFFFFFu, send_b.z, partner);
                c0.w = __shfl_sync(0xFFFFFFFFu, send_b.w, partner);
                if (is_odd) { c1 = mine_a; } else { c1 = c0; c0 = mine_a; }

                uint32_t x_off0 = ((base + half_lane) << 3) + (is_odd ? 4u : 0u);
                float4 x0 = __ldg(x_vec + x_off0 + 0u);
                float4 x1 = __ldg(x_vec + x_off0 + 1u);
                float4 x2 = __ldg(x_vec + x_off0 + 2u);
                float4 x3 = __ldg(x_vec + x_off0 + 3u);
                float4 d0 = decode_fp8x4(c0.x);
                float4 d1 = decode_fp8x4(c0.y);
                float4 d2 = decode_fp8x4(c0.z);
                float4 d3 = decode_fp8x4(c0.w);
                a0 = fmaf(d0.x, x0.x, a0); a0 = fmaf(d0.y, x0.y, a0); a0 = fmaf(d0.z, x0.z, a0); a0 = fmaf(d0.w, x0.w, a0);
                a1 = fmaf(d1.x, x1.x, a1); a1 = fmaf(d1.y, x1.y, a1); a1 = fmaf(d1.z, x1.z, a1); a1 = fmaf(d1.w, x1.w, a1);
                a2 = fmaf(d2.x, x2.x, a2); a2 = fmaf(d2.y, x2.y, a2); a2 = fmaf(d2.z, x2.z, a2); a2 = fmaf(d2.w, x2.w, a2);
                a3 = fmaf(d3.x, x3.x, a3); a3 = fmaf(d3.y, x3.y, a3); a3 = fmaf(d3.z, x3.z, a3); a3 = fmaf(d3.w, x3.w, a3);

                uint32_t x_off1 = x_off0 + 128u;
                x0 = __ldg(x_vec + x_off1 + 0u);
                x1 = __ldg(x_vec + x_off1 + 1u);
                x2 = __ldg(x_vec + x_off1 + 2u);
                x3 = __ldg(x_vec + x_off1 + 3u);
                d0 = decode_fp8x4(c1.x);
                d1 = decode_fp8x4(c1.y);
                d2 = decode_fp8x4(c1.z);
                d3 = decode_fp8x4(c1.w);
                a0 = fmaf(d0.x, x0.x, a0); a0 = fmaf(d0.y, x0.y, a0); a0 = fmaf(d0.z, x0.z, a0); a0 = fmaf(d0.w, x0.w, a0);
                a1 = fmaf(d1.x, x1.x, a1); a1 = fmaf(d1.y, x1.y, a1); a1 = fmaf(d1.z, x1.z, a1); a1 = fmaf(d1.w, x1.w, a1);
                a2 = fmaf(d2.x, x2.x, a2); a2 = fmaf(d2.y, x2.y, a2); a2 = fmaf(d2.z, x2.z, a2); a2 = fmaf(d2.w, x2.w, a2);
                a3 = fmaf(d3.x, x3.x, a3); a3 = fmaf(d3.y, x3.y, a3); a3 = fmaf(d3.z, x3.z, a3); a3 = fmaf(d3.w, x3.w, a3);

                w_lo = nw_lo; w_hi = nw_hi;
            }
            float s = (a0 + a1) + (a2 + a3);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 8);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 16);
            if (lane == 0u) {
                float sc = (row_scale != nullptr) ? __ldg(row_scale + v) : 1.0f;
                out_row[v] = s * sc;
            }
        }
    } else {
        uint32_t k16 = k_cols >> 4;
        for (uint32_t idx = blockIdx.x * 4u + warp; idx < cnt; idx += stride_w) {
            uint32_t v = __ldg(row_cands + idx);
            const uint4* w_vec = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(v) * k_cols);
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint32_t c = lane; c < k16; c += 32u) {
                uint4 w16 = __ldg(w_vec + c);
                uint32_t base4 = c << 2;
                float4 x0 = __ldg(x_vec + base4 + 0u);
                float4 x1 = __ldg(x_vec + base4 + 1u);
                float4 x2 = __ldg(x_vec + base4 + 2u);
                float4 x3 = __ldg(x_vec + base4 + 3u);
                float4 d0 = decode_fp8x4(w16.x);
                float4 d1 = decode_fp8x4(w16.y);
                float4 d2 = decode_fp8x4(w16.z);
                float4 d3 = decode_fp8x4(w16.w);
                a0 = fmaf(d0.x, x0.x, a0); a0 = fmaf(d0.y, x0.y, a0); a0 = fmaf(d0.z, x0.z, a0); a0 = fmaf(d0.w, x0.w, a0);
                a1 = fmaf(d1.x, x1.x, a1); a1 = fmaf(d1.y, x1.y, a1); a1 = fmaf(d1.z, x1.z, a1); a1 = fmaf(d1.w, x1.w, a1);
                a2 = fmaf(d2.x, x2.x, a2); a2 = fmaf(d2.y, x2.y, a2); a2 = fmaf(d2.z, x2.z, a2); a2 = fmaf(d2.w, x2.w, a2);
                a3 = fmaf(d3.x, x3.x, a3); a3 = fmaf(d3.y, x3.y, a3); a3 = fmaf(d3.z, x3.z, a3); a3 = fmaf(d3.w, x3.w, a3);
            }
            float sum = wave32_sum((a0 + a1) + (a2 + a3));
            if (lane == 0u) {
                float sc = (row_scale != nullptr) ? __ldg(row_scale + v) : 1.0f;
                out_row[v] = sum * sc;
            }
        }
    }
}

// Kernel 3b (Wave 20F-1): Single-pass batched exact FP8 rescore for ALL overflowing rows
// (`cand_count[r] > max_cand`). Instant return (~2 us) when `ov_mask == 0u`.
// Reads `w_fp8` EXACTLY ONCE across the grid regardless of how many rows overflow (`1..16`),
// preserving 0-ULP bit-exact FP32 summation order matching `smalltide_lmhead_fp8_rescore_cands`.
// Grid: (min(ceil(n_rows / 4), 192), 1, 1), Block: 128 (4 warps/block).
extern "C" __global__ void smalltide_lmhead_fp8_rescore_overflow_batch(
    float* __restrict__ logits,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scale,
    const uint32_t* __restrict__ cand_count,
    uint32_t m_rows,
    uint32_t n_rows,
    uint32_t k_cols,
    uint32_t max_cand
) {
    st_pdl_wait();
    uint32_t ov_mask = 0u;
    for (uint32_t r = 0u; r < m_rows; ++r) {
        if (cand_count[r] > max_cand) {
            ov_mask |= (1u << r);
        }
    }
    if (ov_mask == 0u) return;

    __shared__ uint8_t s_ov_rows[16];
    __shared__ uint32_t s_n_ov;
    __shared__ float s_a0[4][16][32];
    __shared__ float s_a1[4][16][32];
    __shared__ float s_a2[4][16][32];
    __shared__ float s_a3[4][16][32];

    if (threadIdx.x == 0u) {
        uint32_t n = 0u;
        uint32_t m = ov_mask;
        while (m != 0u) {
            uint32_t r = __ffs(m) - 1u;
            s_ov_rows[n++] = static_cast<uint8_t>(r);
            m &= (m - 1u);
        }
        s_n_ov = n;
    }
    __syncthreads();

    uint32_t n_ov = s_n_ov;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t stride_w = gridDim.x * 4u;
    bool use_256 = ((k_cols & 1023u) == 0u) && ((reinterpret_cast<uintptr_t>(w_fp8) & 31u) == 0u);

    if (use_256) {
        uint32_t k32 = k_cols >> 5;
        uint32_t partner = lane ^ 16u;
        bool is_odd = (lane >= 16u);
        uint32_t half_lane = lane & 15u;
        if (n_ov == 1u) {
            uint32_t r0 = static_cast<uint32_t>(s_ov_rows[0]);
            const float4* x_vec = reinterpret_cast<const float4*>(x + static_cast<size_t>(r0) * k_cols);
            float* out_row = logits + static_cast<size_t>(r0) * n_rows;
            for (uint32_t v = blockIdx.x * 4u + warp; v < n_rows; v += stride_w) {
                const uint8_t* w_row = w_fp8 + static_cast<size_t>(v) * k_cols;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                uint4 w_lo, w_hi;
                st_ld_efl2_256(w_row + (lane << 5), w_lo, w_hi);
                for (uint32_t base = 0u; base < k32; base += 32u) {
                    uint32_t b_next = base + 32u;
                    uint4 nw_lo, nw_hi;
                    if (b_next < k32) st_ld_efl2_256(w_row + ((b_next + lane) << 5), nw_lo, nw_hi);

                    uint4 mine_a = is_odd ? w_hi : w_lo;
                    uint4 send_b = is_odd ? w_lo : w_hi;
                    uint4 c0, c1;
                    c0.x = __shfl_sync(0xFFFFFFFFu, send_b.x, partner);
                    c0.y = __shfl_sync(0xFFFFFFFFu, send_b.y, partner);
                    c0.z = __shfl_sync(0xFFFFFFFFu, send_b.z, partner);
                    c0.w = __shfl_sync(0xFFFFFFFFu, send_b.w, partner);
                    if (is_odd) { c1 = mine_a; } else { c1 = c0; c0 = mine_a; }

                    uint32_t x_off0 = ((base + half_lane) << 3) + (is_odd ? 4u : 0u);
                    float4 x0 = __ldg(x_vec + x_off0 + 0u);
                    float4 x1 = __ldg(x_vec + x_off0 + 1u);
                    float4 x2 = __ldg(x_vec + x_off0 + 2u);
                    float4 x3 = __ldg(x_vec + x_off0 + 3u);
                    float4 d0 = decode_fp8x4(c0.x);
                    float4 d1 = decode_fp8x4(c0.y);
                    float4 d2 = decode_fp8x4(c0.z);
                    float4 d3 = decode_fp8x4(c0.w);
                    a0 = fmaf(d0.x, x0.x, a0); a0 = fmaf(d0.y, x0.y, a0); a0 = fmaf(d0.z, x0.z, a0); a0 = fmaf(d0.w, x0.w, a0);
                    a1 = fmaf(d1.x, x1.x, a1); a1 = fmaf(d1.y, x1.y, a1); a1 = fmaf(d1.z, x1.z, a1); a1 = fmaf(d1.w, x1.w, a1);
                    a2 = fmaf(d2.x, x2.x, a2); a2 = fmaf(d2.y, x2.y, a2); a2 = fmaf(d2.z, x2.z, a2); a2 = fmaf(d2.w, x2.w, a2);
                    a3 = fmaf(d3.x, x3.x, a3); a3 = fmaf(d3.y, x3.y, a3); a3 = fmaf(d3.z, x3.z, a3); a3 = fmaf(d3.w, x3.w, a3);

                    uint32_t x_off1 = x_off0 + 128u;
                    x0 = __ldg(x_vec + x_off1 + 0u);
                    x1 = __ldg(x_vec + x_off1 + 1u);
                    x2 = __ldg(x_vec + x_off1 + 2u);
                    x3 = __ldg(x_vec + x_off1 + 3u);
                    d0 = decode_fp8x4(c1.x);
                    d1 = decode_fp8x4(c1.y);
                    d2 = decode_fp8x4(c1.z);
                    d3 = decode_fp8x4(c1.w);
                    a0 = fmaf(d0.x, x0.x, a0); a0 = fmaf(d0.y, x0.y, a0); a0 = fmaf(d0.z, x0.z, a0); a0 = fmaf(d0.w, x0.w, a0);
                    a1 = fmaf(d1.x, x1.x, a1); a1 = fmaf(d1.y, x1.y, a1); a1 = fmaf(d1.z, x1.z, a1); a1 = fmaf(d1.w, x1.w, a1);
                    a2 = fmaf(d2.x, x2.x, a2); a2 = fmaf(d2.y, x2.y, a2); a2 = fmaf(d2.z, x2.z, a2); a2 = fmaf(d2.w, x2.w, a2);
                    a3 = fmaf(d3.x, x3.x, a3); a3 = fmaf(d3.y, x3.y, a3); a3 = fmaf(d3.z, x3.z, a3); a3 = fmaf(d3.w, x3.w, a3);

                    w_lo = nw_lo; w_hi = nw_hi;
                }
                float s = (a0 + a1) + (a2 + a3);
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 8);
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 16);
                if (lane == 0u) {
                    float sc = (row_scale != nullptr) ? __ldg(row_scale + v) : 1.0f;
                    out_row[v] = s * sc;
                }
            }
        } else {
            for (uint32_t v = blockIdx.x * 4u + warp; v < n_rows; v += stride_w) {
                const uint8_t* w_row = w_fp8 + static_cast<size_t>(v) * k_cols;
                uint4 w_lo, w_hi;
                st_ld_efl2_256(w_row + (lane << 5), w_lo, w_hi);
                for (uint32_t base = 0u; base < k32; base += 32u) {
                    uint32_t b_next = base + 32u;
                    uint4 nw_lo, nw_hi;
                    if (b_next < k32) st_ld_efl2_256(w_row + ((b_next + lane) << 5), nw_lo, nw_hi);

                    uint4 mine_a = is_odd ? w_hi : w_lo;
                    uint4 send_b = is_odd ? w_lo : w_hi;
                    uint4 c0, c1;
                    c0.x = __shfl_sync(0xFFFFFFFFu, send_b.x, partner);
                    c0.y = __shfl_sync(0xFFFFFFFFu, send_b.y, partner);
                    c0.z = __shfl_sync(0xFFFFFFFFu, send_b.z, partner);
                    c0.w = __shfl_sync(0xFFFFFFFFu, send_b.w, partner);
                    if (is_odd) { c1 = mine_a; } else { c1 = c0; c0 = mine_a; }

                    uint32_t x_off0 = ((base + half_lane) << 3) + (is_odd ? 4u : 0u);
                    bool first = (base == 0u);
                    {
                        float4 d0 = decode_fp8x4(c0.x);
                        float4 d1 = decode_fp8x4(c0.y);
                        float4 d2 = decode_fp8x4(c0.z);
                        float4 d3 = decode_fp8x4(c0.w);
                        for (uint32_t oi = 0u; oi < n_ov; ++oi) {
                            uint32_t r = static_cast<uint32_t>(s_ov_rows[oi]);
                            const float4* x_vec = reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * k_cols);
                            float a0 = first ? 0.0f : s_a0[warp][oi][lane];
                            float a1 = first ? 0.0f : s_a1[warp][oi][lane];
                            float a2 = first ? 0.0f : s_a2[warp][oi][lane];
                            float a3 = first ? 0.0f : s_a3[warp][oi][lane];
                            float4 x0 = __ldg(x_vec + x_off0 + 0u);
                            float4 x1 = __ldg(x_vec + x_off0 + 1u);
                            float4 x2 = __ldg(x_vec + x_off0 + 2u);
                            float4 x3 = __ldg(x_vec + x_off0 + 3u);
                            a0 = fmaf(d0.x, x0.x, a0); a0 = fmaf(d0.y, x0.y, a0); a0 = fmaf(d0.z, x0.z, a0); a0 = fmaf(d0.w, x0.w, a0);
                            a1 = fmaf(d1.x, x1.x, a1); a1 = fmaf(d1.y, x1.y, a1); a1 = fmaf(d1.z, x1.z, a1); a1 = fmaf(d1.w, x1.w, a1);
                            a2 = fmaf(d2.x, x2.x, a2); a2 = fmaf(d2.y, x2.y, a2); a2 = fmaf(d2.z, x2.z, a2); a2 = fmaf(d2.w, x2.w, a2);
                            a3 = fmaf(d3.x, x3.x, a3); a3 = fmaf(d3.y, x3.y, a3); a3 = fmaf(d3.z, x3.z, a3); a3 = fmaf(d3.w, x3.w, a3);
                            s_a0[warp][oi][lane] = a0;
                            s_a1[warp][oi][lane] = a1;
                            s_a2[warp][oi][lane] = a2;
                            s_a3[warp][oi][lane] = a3;
                        }
                    }
                    uint32_t x_off1 = x_off0 + 128u;
                    {
                        float4 d0 = decode_fp8x4(c1.x);
                        float4 d1 = decode_fp8x4(c1.y);
                        float4 d2 = decode_fp8x4(c1.z);
                        float4 d3 = decode_fp8x4(c1.w);
                        for (uint32_t oi = 0u; oi < n_ov; ++oi) {
                            uint32_t r = static_cast<uint32_t>(s_ov_rows[oi]);
                            const float4* x_vec = reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * k_cols);
                            float a0 = s_a0[warp][oi][lane];
                            float a1 = s_a1[warp][oi][lane];
                            float a2 = s_a2[warp][oi][lane];
                            float a3 = s_a3[warp][oi][lane];
                            float4 x0 = __ldg(x_vec + x_off1 + 0u);
                            float4 x1 = __ldg(x_vec + x_off1 + 1u);
                            float4 x2 = __ldg(x_vec + x_off1 + 2u);
                            float4 x3 = __ldg(x_vec + x_off1 + 3u);
                            a0 = fmaf(d0.x, x0.x, a0); a0 = fmaf(d0.y, x0.y, a0); a0 = fmaf(d0.z, x0.z, a0); a0 = fmaf(d0.w, x0.w, a0);
                            a1 = fmaf(d1.x, x1.x, a1); a1 = fmaf(d1.y, x1.y, a1); a1 = fmaf(d1.z, x1.z, a1); a1 = fmaf(d1.w, x1.w, a1);
                            a2 = fmaf(d2.x, x2.x, a2); a2 = fmaf(d2.y, x2.y, a2); a2 = fmaf(d2.z, x2.z, a2); a2 = fmaf(d2.w, x2.w, a2);
                            a3 = fmaf(d3.x, x3.x, a3); a3 = fmaf(d3.y, x3.y, a3); a3 = fmaf(d3.z, x3.z, a3); a3 = fmaf(d3.w, x3.w, a3);
                            s_a0[warp][oi][lane] = a0;
                            s_a1[warp][oi][lane] = a1;
                            s_a2[warp][oi][lane] = a2;
                            s_a3[warp][oi][lane] = a3;
                        }
                    }

                    w_lo = nw_lo; w_hi = nw_hi;
                }
                float sc = (row_scale != nullptr) ? __ldg(row_scale + v) : 1.0f;
                for (uint32_t oi = 0u; oi < n_ov; ++oi) {
                    float s = (s_a0[warp][oi][lane] + s_a1[warp][oi][lane])
                            + (s_a2[warp][oi][lane] + s_a3[warp][oi][lane]);
                    s += __shfl_xor_sync(0xFFFFFFFFu, s, 8);
                    s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
                    s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
                    s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
                    s += __shfl_xor_sync(0xFFFFFFFFu, s, 16);
                    if (lane == 0u) {
                        uint32_t r = static_cast<uint32_t>(s_ov_rows[oi]);
                        logits[static_cast<size_t>(r) * n_rows + v] = s * sc;
                    }
                }
            }
        }
    } else {
        uint32_t k16 = k_cols >> 4;
        for (uint32_t v = blockIdx.x * 4u + warp; v < n_rows; v += stride_w) {
            if (k16 < 32u && lane >= k16) {
                for (uint32_t oi = 0u; oi < n_ov; ++oi) {
                    s_a0[warp][oi][lane] = 0.0f;
                    s_a1[warp][oi][lane] = 0.0f;
                    s_a2[warp][oi][lane] = 0.0f;
                    s_a3[warp][oi][lane] = 0.0f;
                }
            }
            const uint4* w_vec = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(v) * k_cols);
            for (uint32_t c = lane; c < k16; c += 32u) {
                uint4 w16 = __ldg(w_vec + c);
                uint32_t base4 = c << 2;
                bool first = (c < 32u);
                float4 d0 = decode_fp8x4(w16.x);
                float4 d1 = decode_fp8x4(w16.y);
                float4 d2 = decode_fp8x4(w16.z);
                float4 d3 = decode_fp8x4(w16.w);
                for (uint32_t oi = 0u; oi < n_ov; ++oi) {
                    uint32_t r = static_cast<uint32_t>(s_ov_rows[oi]);
                    const float4* x_vec = reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * k_cols);
                    float a0 = first ? 0.0f : s_a0[warp][oi][lane];
                    float a1 = first ? 0.0f : s_a1[warp][oi][lane];
                    float a2 = first ? 0.0f : s_a2[warp][oi][lane];
                    float a3 = first ? 0.0f : s_a3[warp][oi][lane];
                    float4 x0 = __ldg(x_vec + base4 + 0u);
                    float4 x1 = __ldg(x_vec + base4 + 1u);
                    float4 x2 = __ldg(x_vec + base4 + 2u);
                    float4 x3 = __ldg(x_vec + base4 + 3u);
                    a0 = fmaf(d0.x, x0.x, a0); a0 = fmaf(d0.y, x0.y, a0); a0 = fmaf(d0.z, x0.z, a0); a0 = fmaf(d0.w, x0.w, a0);
                    a1 = fmaf(d1.x, x1.x, a1); a1 = fmaf(d1.y, x1.y, a1); a1 = fmaf(d1.z, x1.z, a1); a1 = fmaf(d1.w, x1.w, a1);
                    a2 = fmaf(d2.x, x2.x, a2); a2 = fmaf(d2.y, x2.y, a2); a2 = fmaf(d2.z, x2.z, a2); a2 = fmaf(d2.w, x2.w, a2);
                    a3 = fmaf(d3.x, x3.x, a3); a3 = fmaf(d3.y, x3.y, a3); a3 = fmaf(d3.z, x3.z, a3); a3 = fmaf(d3.w, x3.w, a3);
                    s_a0[warp][oi][lane] = a0;
                    s_a1[warp][oi][lane] = a1;
                    s_a2[warp][oi][lane] = a2;
                    s_a3[warp][oi][lane] = a3;
                }
            }
            float sc = (row_scale != nullptr) ? __ldg(row_scale + v) : 1.0f;
            for (uint32_t oi = 0u; oi < n_ov; ++oi) {
                float sum = wave32_sum((s_a0[warp][oi][lane] + s_a1[warp][oi][lane])
                                     + (s_a2[warp][oi][lane] + s_a3[warp][oi][lane]));
                if (lane == 0u) {
                    uint32_t r = static_cast<uint32_t>(s_ov_rows[oi]);
                    logits[static_cast<size_t>(r) * n_rows + v] = sum * sc;
                }
            }
        }
    }
}

// ===========================================================================
// Wave 12.2: Certified Q4 `lm_head` for Native BF16 Weights (0-ULP Exact!)
// Reuses all screening/init/collect kernels (`init`, `screen_r1/r4/r8/r16`,
// `draft_argmax`, `collect_cands`) 100% unchanged!
// ===========================================================================

// Grid: (ceil(n_rows / 8), 1, 1), Block: 256 (1 warp per vocab row, deterministic zero-atomic!).
extern "C" __global__ void smalltide_lmhead_q4_pack_bf16(
    uint8_t* __restrict__ q4_w,
    uint32_t* __restrict__ q4_meta,
    float2* __restrict__ q4_row_norms,
    const uint16_t* __restrict__ w_bf16,
    uint32_t n_rows,
    uint32_t k_cols
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t v = blockIdx.x * 8u + warp;
    if (v >= n_rows) return;

    uint32_t n_blocks64 = k_cols >> 6;
    uint32_t n_pairs = k_cols >> 7;
    uint32_t k_half = k_cols >> 1;
    uint32_t tid = lane >> 3;
    uint32_t sub = lane & 7u;

    const uint16_t* w_row = w_bf16 + static_cast<size_t>(v) * k_cols;
    uint8_t* q_row = q4_w + static_cast<size_t>(v) * k_half;
    uint32_t* m_row = q4_meta + static_cast<size_t>(v) * n_blocks64;

    float e2_acc = 0.0f;
    float w2_acc = 0.0f;
    bool row_nf = false;

    auto pack_block64 = [&](uint32_t b, uint8_t* dst_pair_base, uint32_t byte_off_in_tid) {
        uint32_t col = (b << 6) + (lane << 1);
        uint32_t pk32 = *reinterpret_cast<const uint32_t*>(w_row + col);
        float w0 = __uint_as_float((pk32 & 0xFFFFu) << 16);
        float w1 = __uint_as_float(pk32 & 0xFFFF0000u);

        bool nf = (!isfinite(w0) || !isfinite(w1));
        bool any_nf = (__ballot_sync(0xFFFFFFFFu, nf) != 0u);

        float w_min = wave32_min(fminf(w0, w1));
        float w_max = wave32_max(fmaxf(w0, w1));

        uint8_t packed1 = 0u;
        half zero_h = __float2half_rn(0.0f);
        half scale_h = __float2half_rn(INFINITY);
        bool block_ok = false;

        if (!any_nf) {
            zero_h = __float2half_rd(w_min);
            float zero_f = __half2float(zero_h);
            if (isfinite(zero_f)) {
                float span = __fsub_ru(w_max, zero_f);
                if (span <= 0.0f) {
                    scale_h = __float2half_rn(0.0f);
                    packed1 = 0u;
                    float e0 = w0 - zero_f;
                    float e1 = w1 - zero_f;
                    e2_acc = fmaf(e0, e0, fmaf(e1, e1, e2_acc));
                    w2_acc = fmaf(zero_f, zero_f, fmaf(zero_f, zero_f, w2_acc));
                    block_ok = true;
                } else {
                    float scale_raw = __fdiv_ru(span, 15.0f);
                    scale_h = __float2half_ru(scale_raw);
                    float scale_f = __half2float(scale_h);
                    if (isfinite(scale_f) && scale_f > 0.0f) {
                        auto quant = [&](float w) -> uint32_t {
                            int q = __float2int_rn(__fdiv_rn(__fsub_rn(w, zero_f), scale_f));
                            if (q < 0) q = 0;
                            if (q > 15) q = 15;
                            return static_cast<uint32_t>(q);
                        };
                        uint32_t q0 = quant(w0);
                        uint32_t q1 = quant(w1);
                        packed1 = static_cast<uint8_t>(q0 | (q1 << 4));
                        float wh0 = fmaf(scale_f, static_cast<float>(q0), zero_f);
                        float wh1 = fmaf(scale_f, static_cast<float>(q1), zero_f);
                        float e0 = w0 - wh0;
                        float e1 = w1 - wh1;
                        e2_acc = fmaf(e0, e0, fmaf(e1, e1, e2_acc));
                        w2_acc = fmaf(wh0, wh0, fmaf(wh1, wh1, w2_acc));
                        block_ok = true;
                    } else {
                        scale_h = __float2half_rn(INFINITY);
                    }
                }
            }
        }
        if (!block_ok) {
            row_nf = true;
        }
        dst_pair_base[(tid << 4) + byte_off_in_tid + sub] = packed1;
        if (lane == 0u) {
            uint32_t z_bits = static_cast<uint32_t>(__half_as_ushort(zero_h));
            uint32_t s_bits = static_cast<uint32_t>(__half_as_ushort(scale_h));
            m_row[b] = z_bits | (s_bits << 16);
        }
    };

    for (uint32_t p = 0u; p < n_pairs; ++p) {
        uint8_t* dst_pair = q_row + (p << 6);
        pack_block64(p << 1, dst_pair, 0u);
        pack_block64((p << 1) + 1u, dst_pair, 8u);
    }

    float e2_sum = wave32_sum(e2_acc);
    float w2_sum = wave32_sum(w2_acc);
    bool any_row_nf = (__ballot_sync(0xFFFFFFFFu, row_nf) != 0u);
    if (lane == 0u) {
        if (any_row_nf || !isfinite(e2_sum) || !isfinite(w2_sum)) {
            q4_row_norms[v] = make_float2(INFINITY, INFINITY);
        } else {
            float err_l2 = fmaf(sqrtf(fmaxf(e2_sum, 0.0f)), 1.002f, 1.0e-6f);
            float w_l2 = fmaf(sqrtf(fmaxf(w2_sum, 0.0f)), 1.002f, 1.0e-6f);
            q4_row_norms[v] = make_float2(err_l2, w_l2);
        }
    }
}

// Exact BF16 rescore of ONLY the winning `argmax_q4[r]` row per verify row (`6 KB/row`).
// Grid: (m_rows, 1, 1), Block: 256 (8 warps cooperating on one row).
extern "C" __global__ void smalltide_lmhead_bf16_rescore_top1(
    uint32_t* __restrict__ best_lb_buf,
    const float* __restrict__ x,
    const uint16_t* __restrict__ w_bf16,
    uint32_t n_rows,
    uint32_t k_cols
) {
    uint32_t r = blockIdx.x;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    st_pdl_wait();

    unsigned long long pk = reinterpret_cast<const unsigned long long*>(best_lb_buf)[r];
    if (pk == 0ULL) {
        if (threadIdx.x == 0u) {
            reinterpret_cast<float*>(best_lb_buf + 64u)[r] = -INFINITY;
            best_lb_buf[80u + r] = 0u;
        }
        return;
    }
    uint32_t v = static_cast<uint32_t>(pk & 0xFFFFFFFFu);
    if (v >= n_rows) v = 0u;

    const float4* x_vec = reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * k_cols);
    const uint16_t* w_row = w_bf16 + static_cast<size_t>(v) * k_cols;
    float acc = 0.0f;
    if ((k_cols & 15u) == 0u && ((reinterpret_cast<uintptr_t>(w_row) & 31u) == 0u)) {
        uint32_t k16 = k_cols >> 4;
        uint32_t c0 = threadIdx.x;
        if (c0 < k16) {
            uint4 w_lo, w_hi;
            st_ld_efl2_256(w_row + (c0 << 4), w_lo, w_hi);
            for (uint32_t c = c0; c < k16; c += blockDim.x) {
                uint32_t cn = c + blockDim.x;
                uint4 nw_lo, nw_hi;
                if (cn < k16) st_ld_efl2_256(w_row + (cn << 4), nw_lo, nw_hi);
                uint32_t base4 = c << 2;
                float4 x0 = __ldg(x_vec + base4 + 0u);
                float4 x1 = __ldg(x_vec + base4 + 1u);
                float4 x2 = __ldg(x_vec + base4 + 2u);
                float4 x3 = __ldg(x_vec + base4 + 3u);
                acc = fmaf(__uint_as_float((w_lo.x & 0xFFFFu) << 16), x0.x, acc);
                acc = fmaf(__uint_as_float(w_lo.x & 0xFFFF0000u), x0.y, acc);
                acc = fmaf(__uint_as_float((w_lo.y & 0xFFFFu) << 16), x0.z, acc);
                acc = fmaf(__uint_as_float(w_lo.y & 0xFFFF0000u), x0.w, acc);
                acc = fmaf(__uint_as_float((w_lo.z & 0xFFFFu) << 16), x1.x, acc);
                acc = fmaf(__uint_as_float(w_lo.z & 0xFFFF0000u), x1.y, acc);
                acc = fmaf(__uint_as_float((w_lo.w & 0xFFFFu) << 16), x1.z, acc);
                acc = fmaf(__uint_as_float(w_lo.w & 0xFFFF0000u), x1.w, acc);
                acc = fmaf(__uint_as_float((w_hi.x & 0xFFFFu) << 16), x2.x, acc);
                acc = fmaf(__uint_as_float(w_hi.x & 0xFFFF0000u), x2.y, acc);
                acc = fmaf(__uint_as_float((w_hi.y & 0xFFFFu) << 16), x2.z, acc);
                acc = fmaf(__uint_as_float(w_hi.y & 0xFFFF0000u), x2.w, acc);
                acc = fmaf(__uint_as_float((w_hi.z & 0xFFFFu) << 16), x3.x, acc);
                acc = fmaf(__uint_as_float(w_hi.z & 0xFFFF0000u), x3.y, acc);
                acc = fmaf(__uint_as_float((w_hi.w & 0xFFFFu) << 16), x3.z, acc);
                acc = fmaf(__uint_as_float(w_hi.w & 0xFFFF0000u), x3.w, acc);
                w_lo = nw_lo; w_hi = nw_hi;
            }
        }
    } else {
        const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);
        uint32_t k8 = k_cols >> 3;
        for (uint32_t c = threadIdx.x; c < k8; c += blockDim.x) {
            uint4 w8 = __ldg(w_vec + c);
            uint32_t base4 = c << 1;
            float4 x0 = __ldg(x_vec + base4 + 0u);
            float4 x1 = __ldg(x_vec + base4 + 1u);
            acc = fmaf(__uint_as_float((w8.x & 0xFFFFu) << 16), x0.x, acc);
            acc = fmaf(__uint_as_float(w8.x & 0xFFFF0000u), x0.y, acc);
            acc = fmaf(__uint_as_float((w8.y & 0xFFFFu) << 16), x0.z, acc);
            acc = fmaf(__uint_as_float(w8.y & 0xFFFF0000u), x0.w, acc);
            acc = fmaf(__uint_as_float((w8.z & 0xFFFFu) << 16), x1.x, acc);
            acc = fmaf(__uint_as_float(w8.z & 0xFFFF0000u), x1.y, acc);
            acc = fmaf(__uint_as_float((w8.w & 0xFFFFu) << 16), x1.z, acc);
            acc = fmaf(__uint_as_float(w8.w & 0xFFFF0000u), x1.w, acc);
        }
    }
    float wsum = wave32_sum(acc);
    __shared__ float sm[8];
    if (lane == 0u) sm[warp] = wsum;
    __syncthreads();
    if (warp == 0u) {
        float val = (lane < 8u) ? sm[lane] : 0.0f;
        val = wave32_sum(val);
        if (lane == 0u) {
            float eps = fmaxf(1.0e-4f, fabsf(val) * 1.0e-5f);
            reinterpret_cast<float*>(best_lb_buf + 64u)[r] = val - eps;
            best_lb_buf[80u + r] = v;
        }
    }
}

// Exact BF16 rescore of surviving non-overflowing `cand_ids[r, 0..cand_count[r]]`.
// Wave 20F-1: Rows with `cand_count[r] > max_cand` return immediately and are rescored in ONE
// single pass over `w_bf16` by `smalltide_lmhead_bf16_rescore_overflow_batch`.
// Uses 256-bit `LDG.E.EF.EFL2.LTC256B.256` streaming loads with 1-ahead prefetch on Blackwell.
// Grid: (grid_x, m_rows, 1), Block: 128 (4 warps/block).
extern "C" __global__ void smalltide_lmhead_bf16_rescore_cands(
    float* __restrict__ logits,
    const float* __restrict__ x,
    const uint16_t* __restrict__ w_bf16,
    const uint32_t* __restrict__ cand_ids,
    const uint32_t* __restrict__ cand_count,
    uint32_t n_rows,
    uint32_t k_cols,
    uint32_t max_cand
) {
    uint32_t r = blockIdx.y;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    st_pdl_wait();
    uint32_t cnt = cand_count[r];
    if (cnt == 0u || cnt > max_cand) return;

    const float4* x_vec = reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * k_cols);
    const uint32_t* row_cands = cand_ids + static_cast<size_t>(r) * max_cand;
    float* out_row = logits + static_cast<size_t>(r) * n_rows;
    uint32_t stride_w = gridDim.x * 4u;
    bool use_256 = ((k_cols & 511u) == 0u) && ((reinterpret_cast<uintptr_t>(w_bf16) & 31u) == 0u);

    if (use_256) {
        // Wave 16B: Full 32-lane x 32B (1024B/iter) Blackwell `LDG.E.EF.EFL2.LTC256B.256`
        // streaming loads with 1-ahead prefetch, while preserving EXACT 0-ULP FP32 summation
        // order of the original k8 loop (`lane 0..15` = orig even lanes `2*lane`,
        // `lane 16..31` = orig odd lanes `2*(lane-16)+1`).
        uint32_t k16 = k_cols >> 4;
        uint32_t partner = lane ^ 16u;
        bool is_odd = (lane >= 16u);
        uint32_t half_lane = lane & 15u;
        for (uint32_t idx = blockIdx.x * 4u + warp; idx < cnt; idx += stride_w) {
            uint32_t v = __ldg(row_cands + idx);
            const uint16_t* w_row = w_bf16 + static_cast<size_t>(v) * k_cols;
            float a0 = 0.0f, a1 = 0.0f;
            uint4 w_lo, w_hi;
            st_ld_efl2_256(w_row + (lane << 4), w_lo, w_hi);
            for (uint32_t base = 0u; base < k16; base += 32u) {
                uint32_t b_next = base + 32u;
                uint4 nw_lo, nw_hi;
                if (b_next < k16) st_ld_efl2_256(w_row + ((b_next + lane) << 4), nw_lo, nw_hi);

                // First chunk in exact original order (`base*2 + 2*half_lane + is_odd`):
                //   even lanes use own `w_lo`; odd lanes use partner's `w_hi`.
                // Second chunk (`base*2 + 32 + 2*half_lane + is_odd`):
                //   even lanes use partner's `w_lo`; odd lanes use own `w_hi`.
                uint4 mine_a = is_odd ? w_hi : w_lo;
                uint4 send_b = is_odd ? w_lo : w_hi;
                uint4 c0, c1;
                c0.x = __shfl_sync(0xFFFFFFFFu, send_b.x, partner);
                c0.y = __shfl_sync(0xFFFFFFFFu, send_b.y, partner);
                c0.z = __shfl_sync(0xFFFFFFFFu, send_b.z, partner);
                c0.w = __shfl_sync(0xFFFFFFFFu, send_b.w, partner);
                if (is_odd) { c1 = mine_a; } else { c1 = c0; c0 = mine_a; }

                uint32_t x_off0 = ((base + half_lane) << 2) + (is_odd ? 2u : 0u);
                float4 x0 = __ldg(x_vec + x_off0 + 0u);
                float4 x1 = __ldg(x_vec + x_off0 + 1u);
                a0 = fmaf(__uint_as_float((c0.x & 0xFFFFu) << 16), x0.x, a0);
                a0 = fmaf(__uint_as_float(c0.x & 0xFFFF0000u), x0.y, a0);
                a0 = fmaf(__uint_as_float((c0.y & 0xFFFFu) << 16), x0.z, a0);
                a0 = fmaf(__uint_as_float(c0.y & 0xFFFF0000u), x0.w, a0);
                a1 = fmaf(__uint_as_float((c0.z & 0xFFFFu) << 16), x1.x, a1);
                a1 = fmaf(__uint_as_float(c0.z & 0xFFFF0000u), x1.y, a1);
                a1 = fmaf(__uint_as_float((c0.w & 0xFFFFu) << 16), x1.z, a1);
                a1 = fmaf(__uint_as_float(c0.w & 0xFFFF0000u), x1.w, a1);

                uint32_t x_off1 = ((base + 16u + half_lane) << 2) + (is_odd ? 2u : 0u);
                float4 x2 = __ldg(x_vec + x_off1 + 0u);
                float4 x3 = __ldg(x_vec + x_off1 + 1u);
                a0 = fmaf(__uint_as_float((c1.x & 0xFFFFu) << 16), x2.x, a0);
                a0 = fmaf(__uint_as_float(c1.x & 0xFFFF0000u), x2.y, a0);
                a0 = fmaf(__uint_as_float((c1.y & 0xFFFFu) << 16), x2.z, a0);
                a0 = fmaf(__uint_as_float(c1.y & 0xFFFF0000u), x2.w, a0);
                a1 = fmaf(__uint_as_float((c1.z & 0xFFFFu) << 16), x3.x, a1);
                a1 = fmaf(__uint_as_float(c1.z & 0xFFFF0000u), x3.y, a1);
                a1 = fmaf(__uint_as_float((c1.w & 0xFFFFu) << 16), x3.z, a1);
                a1 = fmaf(__uint_as_float(c1.w & 0xFFFF0000u), x3.w, a1);

                w_lo = nw_lo; w_hi = nw_hi;
            }
            // Exact butterfly matching orig_lane = (lane & 15)*2 + (lane >> 4) with offsets 16,8,4,2,1:
            float s = a0 + a1;
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 8);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 16);
            if (lane == 0u) {
                out_row[v] = s;
            }
        }
    } else {
        uint32_t k8 = k_cols >> 3;
        for (uint32_t idx = blockIdx.x * 4u + warp; idx < cnt; idx += stride_w) {
            uint32_t v = __ldg(row_cands + idx);
            const uint4* w_vec = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(v) * k_cols);
            float a0 = 0.0f, a1 = 0.0f;
            for (uint32_t c = lane; c < k8; c += 32u) {
                uint4 w8 = __ldg(w_vec + c);
                uint32_t base4 = c << 1;
                float4 x0 = __ldg(x_vec + base4 + 0u);
                float4 x1 = __ldg(x_vec + base4 + 1u);
                a0 = fmaf(__uint_as_float((w8.x & 0xFFFFu) << 16), x0.x, a0);
                a0 = fmaf(__uint_as_float(w8.x & 0xFFFF0000u), x0.y, a0);
                a0 = fmaf(__uint_as_float((w8.y & 0xFFFFu) << 16), x0.z, a0);
                a0 = fmaf(__uint_as_float(w8.y & 0xFFFF0000u), x0.w, a0);
                a1 = fmaf(__uint_as_float((w8.z & 0xFFFFu) << 16), x1.x, a1);
                a1 = fmaf(__uint_as_float(w8.z & 0xFFFF0000u), x1.y, a1);
                a1 = fmaf(__uint_as_float((w8.w & 0xFFFFu) << 16), x1.z, a1);
                a1 = fmaf(__uint_as_float(w8.w & 0xFFFF0000u), x1.w, a1);
            }
            float sum = wave32_sum(a0 + a1);
            if (lane == 0u) {
                out_row[v] = sum;
            }
        }
    }
}

// Kernel 3b-BF16 (Wave 20F-1): Single-pass batched exact BF16 rescore for ALL overflowing rows
// (`cand_count[r] > max_cand`). Instant return (~2 us) when `ov_mask == 0u`.
// Reads `w_bf16` EXACTLY ONCE across the grid regardless of how many rows overflow (`1..16`),
// preserving 0-ULP bit-exact FP32 summation order matching `smalltide_lmhead_bf16_rescore_cands`.
// Grid: (min(ceil(n_rows / 4), 192), 1, 1), Block: 128 (4 warps/block).
extern "C" __global__ void smalltide_lmhead_bf16_rescore_overflow_batch(
    float* __restrict__ logits,
    const float* __restrict__ x,
    const uint16_t* __restrict__ w_bf16,
    const uint32_t* __restrict__ cand_count,
    uint32_t m_rows,
    uint32_t n_rows,
    uint32_t k_cols,
    uint32_t max_cand
) {
    st_pdl_wait();
    uint32_t ov_mask = 0u;
    for (uint32_t r = 0u; r < m_rows; ++r) {
        if (cand_count[r] > max_cand) {
            ov_mask |= (1u << r);
        }
    }
    if (ov_mask == 0u) return;

    __shared__ uint8_t s_ov_rows[16];
    __shared__ uint32_t s_n_ov;
    __shared__ float s_a0[4][16][32];
    __shared__ float s_a1[4][16][32];

    if (threadIdx.x == 0u) {
        uint32_t n = 0u;
        uint32_t m = ov_mask;
        while (m != 0u) {
            uint32_t r = __ffs(m) - 1u;
            s_ov_rows[n++] = static_cast<uint8_t>(r);
            m &= (m - 1u);
        }
        s_n_ov = n;
    }
    __syncthreads();

    uint32_t n_ov = s_n_ov;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t stride_w = gridDim.x * 4u;
    bool use_256 = ((k_cols & 511u) == 0u) && ((reinterpret_cast<uintptr_t>(w_bf16) & 31u) == 0u);

    if (use_256) {
        uint32_t k16 = k_cols >> 4;
        uint32_t partner = lane ^ 16u;
        bool is_odd = (lane >= 16u);
        uint32_t half_lane = lane & 15u;
        if (n_ov == 1u) {
            uint32_t r0 = static_cast<uint32_t>(s_ov_rows[0]);
            const float4* x_vec = reinterpret_cast<const float4*>(x + static_cast<size_t>(r0) * k_cols);
            float* out_row = logits + static_cast<size_t>(r0) * n_rows;
            for (uint32_t v = blockIdx.x * 4u + warp; v < n_rows; v += stride_w) {
                const uint16_t* w_row = w_bf16 + static_cast<size_t>(v) * k_cols;
                float a0 = 0.0f, a1 = 0.0f;
                uint4 w_lo, w_hi;
                st_ld_efl2_256(w_row + (lane << 4), w_lo, w_hi);
                for (uint32_t base = 0u; base < k16; base += 32u) {
                    uint32_t b_next = base + 32u;
                    uint4 nw_lo, nw_hi;
                    if (b_next < k16) st_ld_efl2_256(w_row + ((b_next + lane) << 4), nw_lo, nw_hi);

                    uint4 mine_a = is_odd ? w_hi : w_lo;
                    uint4 send_b = is_odd ? w_lo : w_hi;
                    uint4 c0, c1;
                    c0.x = __shfl_sync(0xFFFFFFFFu, send_b.x, partner);
                    c0.y = __shfl_sync(0xFFFFFFFFu, send_b.y, partner);
                    c0.z = __shfl_sync(0xFFFFFFFFu, send_b.z, partner);
                    c0.w = __shfl_sync(0xFFFFFFFFu, send_b.w, partner);
                    if (is_odd) { c1 = mine_a; } else { c1 = c0; c0 = mine_a; }

                    uint32_t x_off0 = ((base + half_lane) << 2) + (is_odd ? 2u : 0u);
                    float4 x0 = __ldg(x_vec + x_off0 + 0u);
                    float4 x1 = __ldg(x_vec + x_off0 + 1u);
                    a0 = fmaf(__uint_as_float((c0.x & 0xFFFFu) << 16), x0.x, a0);
                    a0 = fmaf(__uint_as_float(c0.x & 0xFFFF0000u), x0.y, a0);
                    a0 = fmaf(__uint_as_float((c0.y & 0xFFFFu) << 16), x0.z, a0);
                    a0 = fmaf(__uint_as_float(c0.y & 0xFFFF0000u), x0.w, a0);
                    a1 = fmaf(__uint_as_float((c0.z & 0xFFFFu) << 16), x1.x, a1);
                    a1 = fmaf(__uint_as_float(c0.z & 0xFFFF0000u), x1.y, a1);
                    a1 = fmaf(__uint_as_float((c0.w & 0xFFFFu) << 16), x1.z, a1);
                    a1 = fmaf(__uint_as_float(c0.w & 0xFFFF0000u), x1.w, a1);

                    uint32_t x_off1 = ((base + 16u + half_lane) << 2) + (is_odd ? 2u : 0u);
                    float4 x2 = __ldg(x_vec + x_off1 + 0u);
                    float4 x3 = __ldg(x_vec + x_off1 + 1u);
                    a0 = fmaf(__uint_as_float((c1.x & 0xFFFFu) << 16), x2.x, a0);
                    a0 = fmaf(__uint_as_float(c1.x & 0xFFFF0000u), x2.y, a0);
                    a0 = fmaf(__uint_as_float((c1.y & 0xFFFFu) << 16), x2.z, a0);
                    a0 = fmaf(__uint_as_float(c1.y & 0xFFFF0000u), x2.w, a0);
                    a1 = fmaf(__uint_as_float((c1.z & 0xFFFFu) << 16), x3.x, a1);
                    a1 = fmaf(__uint_as_float(c1.z & 0xFFFF0000u), x3.y, a1);
                    a1 = fmaf(__uint_as_float((c1.w & 0xFFFFu) << 16), x3.z, a1);
                    a1 = fmaf(__uint_as_float(c1.w & 0xFFFF0000u), x3.w, a1);

                    w_lo = nw_lo; w_hi = nw_hi;
                }
                float s = a0 + a1;
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 8);
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 16);
                if (lane == 0u) {
                    out_row[v] = s;
                }
            }
        } else {
            for (uint32_t v = blockIdx.x * 4u + warp; v < n_rows; v += stride_w) {
                const uint16_t* w_row = w_bf16 + static_cast<size_t>(v) * k_cols;
                uint4 w_lo, w_hi;
                st_ld_efl2_256(w_row + (lane << 4), w_lo, w_hi);
                for (uint32_t base = 0u; base < k16; base += 32u) {
                    uint32_t b_next = base + 32u;
                    uint4 nw_lo, nw_hi;
                    if (b_next < k16) st_ld_efl2_256(w_row + ((b_next + lane) << 4), nw_lo, nw_hi);

                    uint4 mine_a = is_odd ? w_hi : w_lo;
                    uint4 send_b = is_odd ? w_lo : w_hi;
                    uint4 c0, c1;
                    c0.x = __shfl_sync(0xFFFFFFFFu, send_b.x, partner);
                    c0.y = __shfl_sync(0xFFFFFFFFu, send_b.y, partner);
                    c0.z = __shfl_sync(0xFFFFFFFFu, send_b.z, partner);
                    c0.w = __shfl_sync(0xFFFFFFFFu, send_b.w, partner);
                    if (is_odd) { c1 = mine_a; } else { c1 = c0; c0 = mine_a; }

                    bool first = (base == 0u);
                    uint32_t x_off0 = ((base + half_lane) << 2) + (is_odd ? 2u : 0u);
                    {
                        float w0 = __uint_as_float((c0.x & 0xFFFFu) << 16);
                        float w1 = __uint_as_float(c0.x & 0xFFFF0000u);
                        float w2 = __uint_as_float((c0.y & 0xFFFFu) << 16);
                        float w3 = __uint_as_float(c0.y & 0xFFFF0000u);
                        float w4 = __uint_as_float((c0.z & 0xFFFFu) << 16);
                        float w5 = __uint_as_float(c0.z & 0xFFFF0000u);
                        float w6 = __uint_as_float((c0.w & 0xFFFFu) << 16);
                        float w7 = __uint_as_float(c0.w & 0xFFFF0000u);
                        for (uint32_t oi = 0u; oi < n_ov; ++oi) {
                            uint32_t r = static_cast<uint32_t>(s_ov_rows[oi]);
                            const float4* x_vec = reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * k_cols);
                            float a0 = first ? 0.0f : s_a0[warp][oi][lane];
                            float a1 = first ? 0.0f : s_a1[warp][oi][lane];
                            float4 x0 = __ldg(x_vec + x_off0 + 0u);
                            float4 x1 = __ldg(x_vec + x_off0 + 1u);
                            a0 = fmaf(w0, x0.x, a0); a0 = fmaf(w1, x0.y, a0); a0 = fmaf(w2, x0.z, a0); a0 = fmaf(w3, x0.w, a0);
                            a1 = fmaf(w4, x1.x, a1); a1 = fmaf(w5, x1.y, a1); a1 = fmaf(w6, x1.z, a1); a1 = fmaf(w7, x1.w, a1);
                            s_a0[warp][oi][lane] = a0;
                            s_a1[warp][oi][lane] = a1;
                        }
                    }
                    uint32_t x_off1 = ((base + 16u + half_lane) << 2) + (is_odd ? 2u : 0u);
                    {
                        float w0 = __uint_as_float((c1.x & 0xFFFFu) << 16);
                        float w1 = __uint_as_float(c1.x & 0xFFFF0000u);
                        float w2 = __uint_as_float((c1.y & 0xFFFFu) << 16);
                        float w3 = __uint_as_float(c1.y & 0xFFFF0000u);
                        float w4 = __uint_as_float((c1.z & 0xFFFFu) << 16);
                        float w5 = __uint_as_float(c1.z & 0xFFFF0000u);
                        float w6 = __uint_as_float((c1.w & 0xFFFFu) << 16);
                        float w7 = __uint_as_float(c1.w & 0xFFFF0000u);
                        for (uint32_t oi = 0u; oi < n_ov; ++oi) {
                            uint32_t r = static_cast<uint32_t>(s_ov_rows[oi]);
                            const float4* x_vec = reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * k_cols);
                            float a0 = s_a0[warp][oi][lane];
                            float a1 = s_a1[warp][oi][lane];
                            float4 x2 = __ldg(x_vec + x_off1 + 0u);
                            float4 x3 = __ldg(x_vec + x_off1 + 1u);
                            a0 = fmaf(w0, x2.x, a0); a0 = fmaf(w1, x2.y, a0); a0 = fmaf(w2, x2.z, a0); a0 = fmaf(w3, x2.w, a0);
                            a1 = fmaf(w4, x3.x, a1); a1 = fmaf(w5, x3.y, a1); a1 = fmaf(w6, x3.z, a1); a1 = fmaf(w7, x3.w, a1);
                            s_a0[warp][oi][lane] = a0;
                            s_a1[warp][oi][lane] = a1;
                        }
                    }

                    w_lo = nw_lo; w_hi = nw_hi;
                }
                for (uint32_t oi = 0u; oi < n_ov; ++oi) {
                    float s = s_a0[warp][oi][lane] + s_a1[warp][oi][lane];
                    s += __shfl_xor_sync(0xFFFFFFFFu, s, 8);
                    s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
                    s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
                    s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
                    s += __shfl_xor_sync(0xFFFFFFFFu, s, 16);
                    if (lane == 0u) {
                        uint32_t r = static_cast<uint32_t>(s_ov_rows[oi]);
                        logits[static_cast<size_t>(r) * n_rows + v] = s;
                    }
                }
            }
        }
    } else {
        uint32_t k8 = k_cols >> 3;
        for (uint32_t v = blockIdx.x * 4u + warp; v < n_rows; v += stride_w) {
            if (k8 < 32u && lane >= k8) {
                for (uint32_t oi = 0u; oi < n_ov; ++oi) {
                    s_a0[warp][oi][lane] = 0.0f;
                    s_a1[warp][oi][lane] = 0.0f;
                }
            }
            const uint4* w_vec = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(v) * k_cols);
            for (uint32_t c = lane; c < k8; c += 32u) {
                uint4 w8 = __ldg(w_vec + c);
                uint32_t base4 = c << 1;
                bool first = (c < 32u);
                float w0 = __uint_as_float((w8.x & 0xFFFFu) << 16);
                float w1 = __uint_as_float(w8.x & 0xFFFF0000u);
                float w2 = __uint_as_float((w8.y & 0xFFFFu) << 16);
                float w3 = __uint_as_float(w8.y & 0xFFFF0000u);
                float w4 = __uint_as_float((w8.z & 0xFFFFu) << 16);
                float w5 = __uint_as_float(w8.z & 0xFFFF0000u);
                float w6 = __uint_as_float((w8.w & 0xFFFFu) << 16);
                float w7 = __uint_as_float(w8.w & 0xFFFF0000u);
                for (uint32_t oi = 0u; oi < n_ov; ++oi) {
                    uint32_t r = static_cast<uint32_t>(s_ov_rows[oi]);
                    const float4* x_vec = reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * k_cols);
                    float a0 = first ? 0.0f : s_a0[warp][oi][lane];
                    float a1 = first ? 0.0f : s_a1[warp][oi][lane];
                    float4 x0 = __ldg(x_vec + base4 + 0u);
                    float4 x1 = __ldg(x_vec + base4 + 1u);
                    a0 = fmaf(w0, x0.x, a0); a0 = fmaf(w1, x0.y, a0); a0 = fmaf(w2, x0.z, a0); a0 = fmaf(w3, x0.w, a0);
                    a1 = fmaf(w4, x1.x, a1); a1 = fmaf(w5, x1.y, a1); a1 = fmaf(w6, x1.z, a1); a1 = fmaf(w7, x1.w, a1);
                    s_a0[warp][oi][lane] = a0;
                    s_a1[warp][oi][lane] = a1;
                }
            }
            for (uint32_t oi = 0u; oi < n_ov; ++oi) {
                float sum = wave32_sum(s_a0[warp][oi][lane] + s_a1[warp][oi][lane]);
                if (lane == 0u) {
                    uint32_t r = static_cast<uint32_t>(s_ov_rows[oi]);
                    logits[static_cast<size_t>(r) * n_rows + v] = sum;
                }
            }
        }
    }
}

// ===========================================================================
// Wave 14A — Lossless 12-bit BF16 (`pico12 v2`) Decode Sidecar
// ===========================================================================
// Exact 2-plane lossless coding of BF16 weights `[N, K]` (`N % 16 == 0`, `K % 32 == 0`):
// - Optional per-row 2-palette mode (`row_pal_bits != nullptr`):
//     Each row gets 1 bit (`0` = normal palette `lut0`, `1` = dead-neuron palette `lut1` for `max_exp < 107`).
//     Each palette stores 15 entries (`lut[0] = 0` for +-0.0, `lut[1..14]` top-14 nonzero exps, `lut[15] = 0` escape).
// - Plane 0 (`lo_bytes`: `u8[N * K]`):
//     palette hit -> `(sign << 7) | mant7` (or `0` for `nib == 0`)
//     outlier     -> `0`
// - Plane 1 (`hi_nibs`: `u8[N * K / 2]`):
//     `(nib0 & 0xF) | ((nib1 & 0xF) << 4)`
// - Fused 16-row-tile CSR outliers (6 B/outlier, ZERO separate launch):
//     `tile_off: u32[N / 16 + 1]`
//     `out_rc:   u32[n_outliers]` = `(local_row_4b << 28) | (col_28b)`
//     `out_val:  u16[n_outliers]` = raw BF16 bits
// Subnormals (`exp == 0 && mant != 0`), infinities, NaNs, and rare exponents escape to `nib == 15`
// and are reconstructed bit-for-bit identically.

struct Pico12ExpMap {
    uint8_t map[256];
};

struct Pico12Seg {
    const uint8_t* lo_bytes;
    const uint8_t* hi_nibs;
    const uint32_t* row_pal_bits;
    const uint32_t* tile_off;
    const uint32_t* out_rc;
    const uint16_t* out_val;
    const float* x;
    float* y;
    uint32_t lut0, lut1, lut2, lut3;
    uint32_t lut1_0, lut1_1, lut1_2, lut1_3;
    uint32_t n_rows;
    uint32_t k_cols;
    uint32_t row_start;
    uint32_t _pad;
};

struct Pico12MultiArgs {
    Pico12Seg seg[8];
    uint32_t n_seg;
    uint32_t total_rows;
};

__device__ __forceinline__ uint32_t pico12_pack_bf16x2_rn(float a, float b) {
#if __CUDA_ARCH__ >= 800
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
#else
    return pack_bf16x2_rne(a, b);
#endif
}

__device__ __forceinline__ float pico12_round_bf16(float v) {
#if __CUDA_ARCH__ >= 800
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %1;" : "=r"(r) : "f"(v));
    return __uint_as_float(r << 16);
#else
    return __uint_as_float(static_cast<uint32_t>(f32_to_bf16_rne(v)) << 16);
#endif
}

__device__ __forceinline__ uint2 pico12_ld_l2_evict_u2(const uint2* p) {
#if __CUDA_ARCH__ >= 800
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    uint2 v;
    asm volatile("ld.global.nc.L1::evict_first.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p), "l"(policy));
    return v;
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ void pico12_ld_l2_evict_pair(
    const uint4* p_lo, const uint2* p_hi, uint4& v_lo, uint2& v_hi
) {
#if __CUDA_ARCH__ >= 800
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    asm volatile("ld.global.nc.L1::evict_first.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(v_lo.x), "=r"(v_lo.y), "=r"(v_lo.z), "=r"(v_lo.w)
                 : "l"(p_lo), "l"(policy));
    asm volatile("ld.global.nc.L1::evict_first.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;"
                 : "=r"(v_hi.x), "=r"(v_hi.y)
                 : "l"(p_hi), "l"(policy));
#else
    v_lo = __ldg(p_lo);
    v_hi = __ldg(p_hi);
#endif
}

// Branchless 4-weight decode: `lo32` holds 4 `lo` bytes, `hi16` holds 4 packed nibbles.
// Returns `uint2{bf16x2(w0, w1), bf16x2(w2, w3)}`.
// When `nib == 0` or `nib == 15`, `exp == 0` and `lo == 0`, so result is exact `0x0000`.
__device__ __forceinline__ uint2 pico12_decode4_bf16x2(
    uint32_t lo32,
    uint32_t hi16,
    uint32_t l0,
    uint32_t l1,
    uint32_t l2,
    uint32_t l3
) {
    uint32_t sel = hi16 & 0x7777u;
    uint32_t e_lo = __byte_perm(l0, l1, sel);
    uint32_t e_hi = __byte_perm(l2, l3, sel);
    // Branchless bit-3 expansion to byte masks (0x00 or 0xFF per byte):
    // Nibbles 0,2 -> bytes 0,2; nibbles 1,3 -> bytes 1,3.
    uint32_t m_even = __byte_perm((hi16 & 0x0808u) >> 3, 0u, 0x4140u) * 0xFFu;
    uint32_t m_odd = __byte_perm((hi16 & 0x8080u) >> 7, 0u, 0x1404u) * 0xFFu;
    uint32_t mask = m_even | m_odd;
    uint32_t exp4 = (e_lo & ~mask) | (e_hi & mask);

    uint32_t lo_p0 = __byte_perm(lo32, 0u, 0x4140u);
    uint32_t ep_p0 = __byte_perm(exp4, 0u, 0x4140u);
    uint32_t w01 = ((lo_p0 & 0x00800080u) << 8) | (ep_p0 << 7) | (lo_p0 & 0x007F007Fu);

    uint32_t lo_p1 = __byte_perm(lo32, 0u, 0x4342u);
    uint32_t ep_p1 = __byte_perm(exp4, 0u, 0x4342u);
    uint32_t w23 = ((lo_p1 & 0x00800080u) << 8) | (ep_p1 << 7) | (lo_p1 & 0x007F007Fu);

    return make_uint2(w01, w23);
}

// 256-bin histogram of 8-bit exponents for all nonzero BF16 weights (`(b & 0x7FFF) != 0`).
// Grid: (<= 512, 1, 1), Block: 256.
extern "C" __global__ void smalltide_bf16_pico12_hist(
    uint32_t* __restrict__ hist256,
    const uint16_t* __restrict__ w_bf16,
    uint32_t n_elems
) {
    __shared__ uint32_t s_hist[256];
    uint32_t tid = threadIdx.x;
    s_hist[tid] = 0u;
    __syncthreads();

    uint32_t n_vec8 = n_elems >> 3;
    const uint4* wv = reinterpret_cast<const uint4*>(w_bf16);
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + tid; i < n_vec8; i += stride) {
        uint4 v = __ldg(wv + i);
        uint32_t words[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            uint16_t b0 = static_cast<uint16_t>(words[j] & 0xFFFFu);
            uint16_t b1 = static_cast<uint16_t>(words[j] >> 16);
            if ((b0 & 0x7FFFu) != 0u) atomicAdd(&s_hist[(b0 >> 7) & 0xFFu], 1u);
            if ((b1 & 0x7FFFu) != 0u) atomicAdd(&s_hist[(b1 >> 7) & 0xFFu], 1u);
        }
    }
    uint32_t tail_start = n_vec8 << 3;
    for (uint32_t i = tail_start + blockIdx.x * blockDim.x + tid; i < n_elems; i += stride) {
        uint16_t b = __ldg(w_bf16 + i);
        if ((b & 0x7FFFu) != 0u) atomicAdd(&s_hist[(b >> 7) & 0xFFu], 1u);
    }
    __syncthreads();
    uint32_t c = s_hist[tid];
    if (c != 0u) atomicAdd(hist256 + tid, c);
}

// Single-pass per-row palette classifier + 2x256-bin exponent histogram.
// Two modes via `exp_thresh`:
// - `exp_thresh <= 255`: legacy mode; rows with `max_nonzero_exp < exp_thresh` go to Palette 1.
// - `exp_thresh > 255`: Wave 16A Palette-0 outlier-mask mode;
//     `base = exp_thresh & 0xFF`, `mask = exp_thresh >> 8` (24-bit window `[base, base + 23]`).
//     Rows with `> (k_cols >> 4)` (6.25%) nonzero elements outside Palette 0's mask go to Palette 1
//     (`hist512[256..512)`); all other rows go into Palette 0 (`hist512[0..256)`).
// Caller must zero `hist512` (512 u32s) and `row_pal_bits` (ceil(n_rows/32) u32s) before launch.
// Grid: (n_rows, 1, 1), Block: 256.
extern "C" __global__ void smalltide_bf16_pico12_row_classify_hist(
    uint32_t* __restrict__ hist512,
    uint32_t* __restrict__ row_pal_bits,
    const uint16_t* __restrict__ w_bf16,
    uint32_t n_rows,
    uint32_t k_cols,
    uint32_t exp_thresh
) {
    uint32_t row = blockIdx.x;
    if (row >= n_rows) return;
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_red[8];
    uint32_t tid = threadIdx.x;
    s_hist[tid] = 0u;
    __syncthreads();

    bool mask_mode = (exp_thresh > 255u);
    uint32_t pal_base = exp_thresh & 0xFFu;
    uint32_t pal_mask = exp_thresh >> 8;

    const uint16_t* wr = w_bf16 + static_cast<size_t>(row) * k_cols;
    uint32_t n_vec8 = k_cols >> 3;
    const uint4* wv = reinterpret_cast<const uint4*>(wr);
    uint32_t lmax = 0u;
    uint32_t lout = 0u;
    for (uint32_t i = tid; i < n_vec8; i += blockDim.x) {
        uint4 v = __ldg(wv + i);
        uint32_t words[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            uint16_t b0 = static_cast<uint16_t>(words[j] & 0xFFFFu);
            uint16_t b1 = static_cast<uint16_t>(words[j] >> 16);
            if ((b0 & 0x7FFFu) != 0u) {
                uint32_t e0 = (b0 >> 7) & 0xFFu;
                atomicAdd(&s_hist[e0], 1u);
                if (mask_mode) {
                    uint32_t d = e0 - pal_base;
                    if (d >= 24u || ((pal_mask >> d) & 1u) == 0u) ++lout;
                } else if (e0 > lmax) {
                    lmax = e0;
                }
            }
            if ((b1 & 0x7FFFu) != 0u) {
                uint32_t e1 = (b1 >> 7) & 0xFFu;
                atomicAdd(&s_hist[e1], 1u);
                if (mask_mode) {
                    uint32_t d = e1 - pal_base;
                    if (d >= 24u || ((pal_mask >> d) & 1u) == 0u) ++lout;
                } else if (e1 > lmax) {
                    lmax = e1;
                }
            }
        }
    }
    for (uint32_t i = (n_vec8 << 3) + tid; i < k_cols; i += blockDim.x) {
        uint16_t b = __ldg(wr + i);
        if ((b & 0x7FFFu) != 0u) {
            uint32_t e = (b >> 7) & 0xFFu;
            atomicAdd(&s_hist[e], 1u);
            if (mask_mode) {
                uint32_t d = e - pal_base;
                if (d >= 24u || ((pal_mask >> d) & 1u) == 0u) ++lout;
            } else if (e > lmax) {
                lmax = e;
            }
        }
    }
    uint32_t pal = 0u;
    if (mask_mode) {
        #pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1) {
            lout += __shfl_xor_sync(0xFFFFFFFFu, lout, off);
        }
        if ((tid & 31u) == 0u) s_red[tid >> 5] = lout;
        __syncthreads();
        uint32_t rout = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) rout += s_red[w];
        pal = (rout > (k_cols >> 4)) ? 1u : 0u;
    } else {
        #pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1) {
            uint32_t o = __shfl_xor_sync(0xFFFFFFFFu, lmax, off);
            if (o > lmax) lmax = o;
        }
        if ((tid & 31u) == 0u) s_red[tid >> 5] = lmax;
        __syncthreads();
        uint32_t rmax = s_red[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) {
            if (s_red[w] > rmax) rmax = s_red[w];
        }
        pal = (rmax < exp_thresh) ? 1u : 0u;
    }
    if (tid == 0u && pal != 0u) {
        atomicOr(&row_pal_bits[row >> 5], 1u << (row & 31u));
    }
    uint32_t c = s_hist[tid];
    if (c != 0u) atomicAdd(hist512 + pal * 256u + tid, c);
}

// Counts `nib == 15` outliers per 16-row tile (`tile_cnt[n_tiles]`).
// Supports single-palette (`row_pal_bits == nullptr`) and 2-palette modes. Zero global atomics!
// Grid: (n_rows / 16, 1, 1), Block: 256.
extern "C" __global__ void smalltide_bf16_pico12_count_tile_outliers(
    uint32_t* __restrict__ tile_cnt,
    const uint32_t* __restrict__ row_pal_bits,
    Pico12ExpMap exp_map0,
    Pico12ExpMap exp_map1,
    const uint16_t* __restrict__ w_bf16,
    uint32_t n_rows,
    uint32_t k_cols
) {
    uint32_t tile = blockIdx.x;
    uint32_t n_tiles = n_rows >> 4;
    if (tile >= n_tiles) return;
    __shared__ uint8_t s_map0[256];
    __shared__ uint8_t s_map1[256];
    __shared__ uint32_t s_red[8];
    uint32_t tid = threadIdx.x;
    s_map0[tid] = exp_map0.map[tid];
    if (row_pal_bits != nullptr) s_map1[tid] = exp_map1.map[tid];
    __syncthreads();

    uint32_t r0 = tile << 4;
    uint32_t tile_pal_mask = 0u;
    if (row_pal_bits != nullptr) {
        tile_pal_mask = (__ldg(row_pal_bits + (r0 >> 5)) >> (r0 & 31u)) & 0xFFFFu;
    }

    uint32_t row_vec8 = k_cols >> 3;
    uint32_t tile_vec8 = 16u * row_vec8;
    const uint4* wv = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(r0) * k_cols);
    uint32_t cnt = 0u;
    for (uint32_t v = tid; v < tile_vec8; v += blockDim.x) {
        uint32_t lrow = v / row_vec8;
        const uint8_t* smap = ((tile_pal_mask >> lrow) & 1u) ? s_map1 : s_map0;
        uint4 w = __ldg(wv + v);
        uint32_t words[4] = {w.x, w.y, w.z, w.w};
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            uint16_t b0 = static_cast<uint16_t>(words[j] & 0xFFFFu);
            uint16_t b1 = static_cast<uint16_t>(words[j] >> 16);
            if ((b0 & 0x7FFFu) != 0u && smap[(b0 >> 7) & 0xFFu] == 15u) ++cnt;
            if ((b1 & 0x7FFFu) != 0u && smap[(b1 >> 7) & 0xFFu] == 15u) ++cnt;
        }
    }
    #pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1) {
        cnt += __shfl_xor_sync(0xFFFFFFFFu, cnt, off);
    }
    if ((tid & 31u) == 0u) s_red[tid >> 5] = cnt;
    __syncthreads();
    if (tid == 0u) {
        uint32_t tot = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) tot += s_red[w];
        tile_cnt[tile] = tot;
    }
}

// GPU packer (1 CTA per 16-row tile): writes `lo_bytes`, `hi_nibs`, and tile-grouped CSR outliers
// (`out_rc = (local_row << 28) | col`, `out_val = raw_bf16`) using shared-mem atomics (ZERO global atomics!).
// Requires `n_rows % 16 == 0`, `k_cols % 32 == 0`. `tile_off` is `nullptr` iff `max_outliers == 0`.
// Grid: (n_rows / 16, 1, 1), Block: 256.
extern "C" __global__ void smalltide_bf16_pico12_pack(
    uint8_t* __restrict__ lo_bytes,
    uint8_t* __restrict__ hi_nibs,
    const uint32_t* __restrict__ row_pal_bits,
    const uint32_t* __restrict__ tile_off,
    uint32_t* __restrict__ out_rc,
    uint16_t* __restrict__ out_val,
    Pico12ExpMap exp_map0,
    Pico12ExpMap exp_map1,
    const uint16_t* __restrict__ w_bf16,
    uint32_t n_rows,
    uint32_t k_cols,
    uint32_t max_outliers
) {
    uint32_t tile = blockIdx.x;
    uint32_t n_tiles = n_rows >> 4;
    if (tile >= n_tiles) return;
    __shared__ uint8_t s_map0[256];
    __shared__ uint8_t s_map1[256];
    __shared__ uint32_t s_out_pos;
    uint32_t tid = threadIdx.x;
    s_map0[tid] = exp_map0.map[tid];
    if (row_pal_bits != nullptr) s_map1[tid] = exp_map1.map[tid];
    uint32_t tile_end = 0u;
    if (tile_off != nullptr) {
        if (tid == 0u) s_out_pos = __ldg(tile_off + tile);
        tile_end = __ldg(tile_off + tile + 1u);
        if (tile_end > max_outliers) tile_end = max_outliers;
    }
    __syncthreads();

    uint32_t r0 = tile << 4;
    uint32_t tile_pal_mask = 0u;
    if (row_pal_bits != nullptr) {
        tile_pal_mask = (__ldg(row_pal_bits + (r0 >> 5)) >> (r0 & 31u)) & 0xFFFFu;
    }

    uint32_t row_vec8 = k_cols >> 3;
    uint32_t tile_vec8 = 16u * row_vec8;
    size_t elem_off = static_cast<size_t>(r0) * k_cols;
    const uint4* wv = reinterpret_cast<const uint4*>(w_bf16 + elem_off);
    uint2* lo_v2 = reinterpret_cast<uint2*>(lo_bytes + elem_off);
    uint32_t* hi_u32 = reinterpret_cast<uint32_t*>(hi_nibs + (elem_off >> 1));

    for (uint32_t v = tid; v < tile_vec8; v += blockDim.x) {
        uint32_t lrow = v / row_vec8;
        uint32_t col0 = (v - lrow * row_vec8) << 3;
        const uint8_t* smap = ((tile_pal_mask >> lrow) & 1u) ? s_map1 : s_map0;
        uint4 w = __ldg(wv + v);
        uint16_t b[8] = {
            static_cast<uint16_t>(w.x & 0xFFFFu),
            static_cast<uint16_t>(w.x >> 16),
            static_cast<uint16_t>(w.y & 0xFFFFu),
            static_cast<uint16_t>(w.y >> 16),
            static_cast<uint16_t>(w.z & 0xFFFFu),
            static_cast<uint16_t>(w.z >> 16),
            static_cast<uint16_t>(w.w & 0xFFFFu),
            static_cast<uint16_t>(w.w >> 16),
        };
        uint32_t lo_w0 = 0u, lo_w1 = 0u, hi_w = 0u;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            uint16_t val = b[j];
            uint32_t nib = 0u;
            uint32_t lo = 0u;
            if ((val & 0x7FFFu) != 0u) {
                nib = smap[(val >> 7) & 0xFFu];
                if (nib == 15u) {
                    lo = 0u;
                    if (tile_off != nullptr) {
                        uint32_t pos = atomicAdd(&s_out_pos, 1u);
                        if (pos < tile_end) {
                            out_rc[pos] = (lrow << 28) | (col0 + j);
                            out_val[pos] = val;
                        }
                    }
                } else {
                    lo = ((static_cast<uint32_t>(val) >> 8) & 0x80u) | (static_cast<uint32_t>(val) & 0x7Fu);
                }
            }
            if (j < 4u) {
                lo_w0 |= (lo << (j * 8u));
            } else {
                lo_w1 |= (lo << ((j - 4u) * 8u));
            }
            hi_w |= (nib << (j * 4u));
        }
        lo_v2[v] = make_uint2(lo_w0, lo_w1);
        hi_u32[v] = hi_w;
    }
}

// Split-K transposed N=16 lossless 12-bit BF16 (`pico12 v2`) decode/verify Tensor Core GEMV.
// Supports optional per-row 2-palette LUT selection (checked ONCE before K-loop) and fused
// 16-row-tile CSR outlier accumulation (ZERO separate outlier kernel launches!).
// Grid: (ceil(total_rows / 16), 1, 1), Block: kw * 32 (`kw` in 1..=8).
// Each `seg.n_rows % 16 == 0`, each `seg.k_cols % 32 == 0`, `1 <= m_rows <= (ALLOW_16 ? 16 : 8)`.
template <bool L2_STREAM, bool ALLOW_16, bool TWO_PAL>
__device__ __forceinline__ void gemv_multi_bf16_pico12_wmma_n16_sk_body(
    Pico12MultiArgs a,
    uint32_t m_rows
) {
    auto ld_pair = [](const uint4* p_lo, const uint2* p_hi, uint4& v_lo, uint2& v_hi) {
        if constexpr (L2_STREAM) {
            pico12_ld_l2_evict_pair(p_lo, p_hi, v_lo, v_hi);
        } else {
            v_lo = __ldg(p_lo);
            v_hi = __ldg(p_hi);
        }
    };

    uint32_t warp = threadIdx.x >> 5;
    uint32_t l = threadIdx.x & 31u;
    uint32_t g = l >> 2;
    uint32_t tid = l & 3u;
    uint32_t kw = blockDim.x >> 5;
    uint32_t n0 = blockIdx.x * 16u;
    if (n0 >= a.total_rows) {
        st_pdl_wait();
        return;
    }

    uint32_t si = 0u;
    #pragma unroll
    for (uint32_t i = 1u; i < 8u; ++i) {
        if (i < a.n_seg && n0 >= a.seg[i].row_start) si = i;
    }
    const Pico12Seg sg = a.seg[si];
    uint32_t n_local = n0 - sg.row_start;
    uint32_t nl = n_local + g;
    uint32_t nh = nl + 8u;
    bool blo = nl < sg.n_rows;
    bool bhi = nh < sg.n_rows;
    const uint32_t k_half = sg.k_cols >> 1;

    // Per-row 2-palette LUT selection ONLY when TWO_PAL == true -> 1-pal keeps 4 LUT regs (<= 64 regs/thr)!
    uint32_t l0_lo = sg.lut0, l1_lo = sg.lut1, l2_lo = sg.lut2, l3_lo = sg.lut3;
    uint32_t l0_hi, l1_hi, l2_hi, l3_hi;
    if constexpr (TWO_PAL) {
        l0_hi = sg.lut0; l1_hi = sg.lut1; l2_hi = sg.lut2; l3_hi = sg.lut3;
        if (sg.row_pal_bits != nullptr) {
            uint32_t w_lo = blo ? __ldg(sg.row_pal_bits + (nl >> 5)) : 0u;
            uint32_t w_hi = bhi ? __ldg(sg.row_pal_bits + (nh >> 5)) : 0u;
            if ((w_lo >> (nl & 31u)) & 1u) {
                l0_lo = sg.lut1_0; l1_lo = sg.lut1_1; l2_lo = sg.lut1_2; l3_lo = sg.lut1_3;
            }
            if ((w_hi >> (nh & 31u)) & 1u) {
                l0_hi = sg.lut1_0; l1_hi = sg.lut1_1; l2_hi = sg.lut1_2; l3_hi = sg.lut1_3;
            }
        }
    } else {
        l0_hi = l0_lo; l1_hi = l1_lo; l2_hi = l2_lo; l3_hi = l3_lo;
    }

    const uint8_t* wlo_lo = sg.lo_bytes + static_cast<size_t>(blo ? nl : 0u) * sg.k_cols;
    const uint8_t* wlo_hi = sg.hi_nibs + static_cast<size_t>(blo ? nl : 0u) * k_half;
    const uint8_t* whi_lo = sg.lo_bytes + static_cast<size_t>(bhi ? nh : 0u) * sg.k_cols;
    const uint8_t* whi_hi = sg.hi_nibs + static_cast<size_t>(bhi ? nh : 0u) * k_half;

    bool oka = g < m_rows;
    const float* xr0 = sg.x + static_cast<size_t>(oka ? g : 0u) * sg.k_cols;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const uint2 zero2 = make_uint2(0u, 0u);
    const bool use_256 = ((sg.k_cols & 127u) == 0u)
        && ((reinterpret_cast<uintptr_t>(sg.lo_bytes) & 31u) == 0u)
        && ((reinterpret_cast<uintptr_t>(sg.hi_nibs) & 15u) == 0u);

    auto ld_hi_u4 = [](const uint4* p_hi) -> uint4 {
        if constexpr (L2_STREAM) { return st_ld_l2_evict_u4(p_hi); } else { return __ldg(p_hi); }
    };

    if (use_256) {
        // Wave 16B: Clean Blackwell 256-bit EFL2 path with 2-deep register software pipelining
        // (`k1` loads issued at TOP of loop BEFORE the 8/16 MMAs of `k0`, matching Wave 13D FP8
        // `n16_sk_r16`!) and compact SHARED:5120 to preserve max per-SM L1 cache carveout.
        uint32_t k_step = kw * 128u;
        uint32_t k0 = warp * 128u;
        if (k0 < sg.k_cols) {
            bool okb = ALLOW_16 && ((g + 8u) < m_rows);
            const float* xr1 = sg.x + static_cast<size_t>(okb ? (g + 8u) : 0u) * sg.k_cols;
            if constexpr (!ALLOW_16) {
                uint4 wla = zero4, wlb = zero4, wha = zero4, whb = zero4;
                uint4 hl = zero4, hh = zero4;
                if (blo) { st_ld_efl2_256(wlo_lo + k0 + tid * 32u, wla, wlb); hl = ld_hi_u4(reinterpret_cast<const uint4*>(wlo_hi + (k0 >> 1) + tid * 16u)); }
                if (bhi) { st_ld_efl2_256(whi_lo + k0 + tid * 32u, wha, whb); hh = ld_hi_u4(reinterpret_cast<const uint4*>(whi_hi + (k0 >> 1) + tid * 16u)); }
                st_pdl_wait();
                for (uint32_t k = k0; k < sg.k_cols; k += k_step) {
                    uint32_t k1 = k + k_step;
                    uint4 nwla = zero4, nwlb = zero4, nwha = zero4, nwhb = zero4;
                    uint4 nhl = zero4, nhh = zero4;
                    if (k1 < sg.k_cols) {
                        if (blo) { st_ld_efl2_256(wlo_lo + k1 + tid * 32u, nwla, nwlb); nhl = ld_hi_u4(reinterpret_cast<const uint4*>(wlo_hi + (k1 >> 1) + tid * 16u)); }
                        if (bhi) { st_ld_efl2_256(whi_lo + k1 + tid * 32u, nwha, nwhb); nhh = ld_hi_u4(reinterpret_cast<const uint4*>(whi_hi + (k1 >> 1) + tid * 16u)); }
                    }
                    const float4* xp = reinterpret_cast<const float4*>(xr0 + k + tid * 32u);
                    #define PICO12_STEP_A(S, LW, HW, LH, HH) do { \
                        uint2 al = pico12_decode4_bf16x2((LW), (LH), l0_lo, l1_lo, l2_lo, l3_lo); \
                        uint2 ah = pico12_decode4_bf16x2((HW), (HH), l0_hi, l1_hi, l2_hi, l3_hi); \
                        float4 xv = oka ? __ldg(xp + (S)) : make_float4(0, 0, 0, 0); \
                        st_mma_m16n8k16_bf16(d0, d1, d2, d3, al.x, ah.x, al.y, ah.y, \
                            pico12_pack_bf16x2_rn(xv.x, xv.y), pico12_pack_bf16x2_rn(xv.z, xv.w), d0, d1, d2, d3); \
                    } while (0)
                    PICO12_STEP_A(0, wla.x, wha.x, hl.x & 0xFFFFu, hh.x & 0xFFFFu);
                    PICO12_STEP_A(1, wla.y, wha.y, hl.x >> 16,     hh.x >> 16);
                    PICO12_STEP_A(2, wla.z, wha.z, hl.y & 0xFFFFu, hh.y & 0xFFFFu);
                    PICO12_STEP_A(3, wla.w, wha.w, hl.y >> 16,     hh.y >> 16);
                    PICO12_STEP_A(4, wlb.x, whb.x, hl.z & 0xFFFFu, hh.z & 0xFFFFu);
                    PICO12_STEP_A(5, wlb.y, whb.y, hl.z >> 16,     hh.z >> 16);
                    PICO12_STEP_A(6, wlb.z, whb.z, hl.w & 0xFFFFu, hh.w & 0xFFFFu);
                    PICO12_STEP_A(7, wlb.w, whb.w, hl.w >> 16,     hh.w >> 16);
                    #undef PICO12_STEP_A
                    wla = nwla; wlb = nwlb; wha = nwha; whb = nwhb; hl = nhl; hh = nhh;
                }
            } else {
                uint4 wla = zero4, wlb = zero4, wha = zero4, whb = zero4;
                uint4 hl = zero4, hh = zero4;
                if (blo) { st_ld_efl2_256(wlo_lo + k0 + tid * 32u, wla, wlb); hl = ld_hi_u4(reinterpret_cast<const uint4*>(wlo_hi + (k0 >> 1) + tid * 16u)); }
                if (bhi) { st_ld_efl2_256(whi_lo + k0 + tid * 32u, wha, whb); hh = ld_hi_u4(reinterpret_cast<const uint4*>(whi_hi + (k0 >> 1) + tid * 16u)); }
                st_pdl_wait();
                for (uint32_t k = k0; k < sg.k_cols; k += k_step) {
                    uint32_t k1 = k + k_step;
                    uint4 nwla = zero4, nwlb = zero4, nwha = zero4, nwhb = zero4;
                    if (k1 < sg.k_cols) {
                        if (blo) st_ld_efl2_256(wlo_lo + k1 + tid * 32u, nwla, nwlb);
                        if (bhi) st_ld_efl2_256(whi_lo + k1 + tid * 32u, nwha, nwhb);
                    }
                    const float4* xp0 = reinterpret_cast<const float4*>(xr0 + k + tid * 32u);
                    const float4* xp1 = reinterpret_cast<const float4*>(xr1 + k + tid * 32u);
                    #define PICO12_R16_256(S, LW, HW, LH, HH) do { \
                        uint2 al = pico12_decode4_bf16x2((LW), (LH), l0_lo, l1_lo, l2_lo, l3_lo); \
                        uint2 ah = pico12_decode4_bf16x2((HW), (HH), l0_hi, l1_hi, l2_hi, l3_hi); \
                        float4 xa = oka ? __ldg(xp0 + (S)) : make_float4(0, 0, 0, 0); \
                        st_mma_m16n8k16_bf16(d0, d1, d2, d3, al.x, ah.x, al.y, ah.y, \
                            pico12_pack_bf16x2_rn(xa.x, xa.y), pico12_pack_bf16x2_rn(xa.z, xa.w), d0, d1, d2, d3); \
                        float4 xb = okb ? __ldg(xp1 + (S)) : make_float4(0, 0, 0, 0); \
                        st_mma_m16n8k16_bf16(e0, e1, e2, e3, al.x, ah.x, al.y, ah.y, \
                            pico12_pack_bf16x2_rn(xb.x, xb.y), pico12_pack_bf16x2_rn(xb.z, xb.w), e0, e1, e2, e3); \
                    } while (0)
                    PICO12_R16_256(0, wla.x, wha.x, hl.x & 0xFFFFu, hh.x & 0xFFFFu);
                    PICO12_R16_256(1, wla.y, wha.y, hl.x >> 16,     hh.x >> 16);
                    PICO12_R16_256(2, wla.z, wha.z, hl.y & 0xFFFFu, hh.y & 0xFFFFu);
                    PICO12_R16_256(3, wla.w, wha.w, hl.y >> 16,     hh.y >> 16);
                    PICO12_R16_256(4, wlb.x, whb.x, hl.z & 0xFFFFu, hh.z & 0xFFFFu);
                    PICO12_R16_256(5, wlb.y, whb.y, hl.z >> 16,     hh.z >> 16);
                    PICO12_R16_256(6, wlb.z, whb.z, hl.w & 0xFFFFu, hh.w & 0xFFFFu);
                    PICO12_R16_256(7, wlb.w, whb.w, hl.w >> 16,     hh.w >> 16);
                    #undef PICO12_R16_256
                    wla = nwla; wlb = nwlb; wha = nwha; whb = nwhb;
                    if (k1 < sg.k_cols) {
                        if (blo) hl = ld_hi_u4(reinterpret_cast<const uint4*>(wlo_hi + (k1 >> 1) + tid * 16u));
                        if (bhi) hh = ld_hi_u4(reinterpret_cast<const uint4*>(whi_hi + (k1 >> 1) + tid * 16u));
                    }
                }
            }
        } else {
            st_pdl_wait();
        }
    } else {
    uint32_t k_step = kw * 64u;
    uint32_t k0 = warp * 64u;
    uint32_t tid_k = tid * 16u;
    uint32_t tid_kh = tid * 8u;

    if (k0 < sg.k_cols) {
        bool ok0 = (k0 + tid_k) < sg.k_cols;
        uint4 wl0 = zero4, wh0 = zero4;
        uint2 hl0 = zero2, hh0 = zero2;
        if (blo && ok0) ld_pair(reinterpret_cast<const uint4*>(wlo_lo + k0 + tid_k), reinterpret_cast<const uint2*>(wlo_hi + (k0 >> 1) + tid_kh), wl0, hl0);
        if (bhi && ok0) ld_pair(reinterpret_cast<const uint4*>(whi_lo + k0 + tid_k), reinterpret_cast<const uint2*>(whi_hi + (k0 >> 1) + tid_kh), wh0, hh0);

        st_pdl_wait();

        if constexpr (!ALLOW_16) {
            for (uint32_t k = k0; k < sg.k_cols; k += k_step) {
                uint32_t k1 = k + k_step;
                bool ok1 = (k1 + tid_k) < sg.k_cols;
                uint4 wl1 = zero4, wh1 = zero4;
                uint2 hl1 = zero2, hh1 = zero2;
                if (blo && ok1) ld_pair(reinterpret_cast<const uint4*>(wlo_lo + k1 + tid_k), reinterpret_cast<const uint2*>(wlo_hi + (k1 >> 1) + tid_kh), wl1, hl1);
                if (bhi && ok1) ld_pair(reinterpret_cast<const uint4*>(whi_lo + k1 + tid_k), reinterpret_cast<const uint2*>(whi_hi + (k1 >> 1) + tid_kh), wh1, hh1);

                bool ok_x = oka && ((k + tid_k) < sg.k_cols);
                const float4* xp = reinterpret_cast<const float4*>(xr0 + (ok_x ? (k + tid_k) : 0u));

                {
                    float4 xv = ok_x ? __ldg(xp + 0) : make_float4(0, 0, 0, 0);
                    uint2 al = pico12_decode4_bf16x2(wl0.x, hl0.x & 0xFFFFu, l0_lo, l1_lo, l2_lo, l3_lo);
                    uint2 ah = pico12_decode4_bf16x2(wh0.x, hh0.x & 0xFFFFu, l0_hi, l1_hi, l2_hi, l3_hi);
                    st_mma_m16n8k16_bf16(d0, d1, d2, d3,
                        al.x, ah.x, al.y, ah.y,
                        pico12_pack_bf16x2_rn(xv.x, xv.y), pico12_pack_bf16x2_rn(xv.z, xv.w),
                        d0, d1, d2, d3);
                }
                {
                    float4 xv = ok_x ? __ldg(xp + 1) : make_float4(0, 0, 0, 0);
                    uint2 al = pico12_decode4_bf16x2(wl0.y, hl0.x >> 16, l0_lo, l1_lo, l2_lo, l3_lo);
                    uint2 ah = pico12_decode4_bf16x2(wh0.y, hh0.x >> 16, l0_hi, l1_hi, l2_hi, l3_hi);
                    st_mma_m16n8k16_bf16(d0, d1, d2, d3,
                        al.x, ah.x, al.y, ah.y,
                        pico12_pack_bf16x2_rn(xv.x, xv.y), pico12_pack_bf16x2_rn(xv.z, xv.w),
                        d0, d1, d2, d3);
                }
                {
                    float4 xv = ok_x ? __ldg(xp + 2) : make_float4(0, 0, 0, 0);
                    uint2 al = pico12_decode4_bf16x2(wl0.z, hl0.y & 0xFFFFu, l0_lo, l1_lo, l2_lo, l3_lo);
                    uint2 ah = pico12_decode4_bf16x2(wh0.z, hh0.y & 0xFFFFu, l0_hi, l1_hi, l2_hi, l3_hi);
                    st_mma_m16n8k16_bf16(d0, d1, d2, d3,
                        al.x, ah.x, al.y, ah.y,
                        pico12_pack_bf16x2_rn(xv.x, xv.y), pico12_pack_bf16x2_rn(xv.z, xv.w),
                        d0, d1, d2, d3);
                }
                {
                    float4 xv = ok_x ? __ldg(xp + 3) : make_float4(0, 0, 0, 0);
                    uint2 al = pico12_decode4_bf16x2(wl0.w, hl0.y >> 16, l0_lo, l1_lo, l2_lo, l3_lo);
                    uint2 ah = pico12_decode4_bf16x2(wh0.w, hh0.y >> 16, l0_hi, l1_hi, l2_hi, l3_hi);
                    st_mma_m16n8k16_bf16(d0, d1, d2, d3,
                        al.x, ah.x, al.y, ah.y,
                        pico12_pack_bf16x2_rn(xv.x, xv.y), pico12_pack_bf16x2_rn(xv.z, xv.w),
                        d0, d1, d2, d3);
                }

                wl0 = wl1; hl0 = hl1; wh0 = wh1; hh0 = hh1;
            }
        } else {
            bool okb = (g + 8u) < m_rows;
            const float* xr1 = sg.x + static_cast<size_t>(okb ? (g + 8u) : 0u) * sg.k_cols;
            for (uint32_t k = k0; k < sg.k_cols; k += k_step) {
                bool ok_k = (k + tid_k) < sg.k_cols;
                uint32_t xoff = ok_k ? (k + tid_k) : 0u;
                #define PICO12_R16_STEP(S, LW, HW, LH, HH) do { \
                    uint2 al = pico12_decode4_bf16x2((LW), (LH), l0_lo, l1_lo, l2_lo, l3_lo); \
                    uint2 ah = pico12_decode4_bf16x2((HW), (HH), l0_hi, l1_hi, l2_hi, l3_hi); \
                    float4 xa = (oka && ok_k) ? __ldg(reinterpret_cast<const float4*>(xr0 + xoff) + (S)) : make_float4(0, 0, 0, 0); \
                    st_mma_m16n8k16_bf16(d0, d1, d2, d3, al.x, ah.x, al.y, ah.y, \
                        pico12_pack_bf16x2_rn(xa.x, xa.y), pico12_pack_bf16x2_rn(xa.z, xa.w), d0, d1, d2, d3); \
                    float4 xb = (okb && ok_k) ? __ldg(reinterpret_cast<const float4*>(xr1 + xoff) + (S)) : make_float4(0, 0, 0, 0); \
                    st_mma_m16n8k16_bf16(e0, e1, e2, e3, al.x, ah.x, al.y, ah.y, \
                        pico12_pack_bf16x2_rn(xb.x, xb.y), pico12_pack_bf16x2_rn(xb.z, xb.w), e0, e1, e2, e3); \
                } while (0)
                PICO12_R16_STEP(0, wl0.x, wh0.x, hl0.x & 0xFFFFu, hh0.x & 0xFFFFu);
                PICO12_R16_STEP(1, wl0.y, wh0.y, hl0.x >> 16,     hh0.x >> 16);
                PICO12_R16_STEP(2, wl0.z, wh0.z, hl0.y & 0xFFFFu, hh0.y & 0xFFFFu);
                PICO12_R16_STEP(3, wl0.w, wh0.w, hl0.y >> 16,     hh0.y >> 16);
                #undef PICO12_R16_STEP

                uint32_t k1 = k + k_step;
                bool ok1 = (k1 + tid_k) < sg.k_cols;
                wl0 = zero4; wh0 = zero4; hl0 = zero2; hh0 = zero2;
                if (blo && ok1) ld_pair(reinterpret_cast<const uint4*>(wlo_lo + k1 + tid_k), reinterpret_cast<const uint2*>(wlo_hi + (k1 >> 1) + tid_kh), wl0, hl0);
                if (bhi && ok1) ld_pair(reinterpret_cast<const uint4*>(whi_lo + k1 + tid_k), reinterpret_cast<const uint2*>(whi_hi + (k1 >> 1) + tid_kh), wh0, hh0);
            }
        }
    } else {
        st_pdl_wait();
    }
    }

    __shared__ float4 s_red[8][32];
    if (kw > 1u) {
        if constexpr (!ALLOW_16) {
            if (warp > 0u) s_red[warp][l] = make_float4(d0, d1, d2, d3);
            __syncthreads();
            if (warp == 0u) {
                for (uint32_t w = 1u; w < kw; ++w) {
                    float4 r = s_red[w][l];
                    d0 += r.x; d1 += r.y; d2 += r.z; d3 += r.w;
                }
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
            if (warp == 0u) {
                for (uint32_t w = 1u; w < kw; ++w) {
                    float4 r = s_red[w][l];
                    e0 += r.x; e1 += r.y; e2 += r.z; e3 += r.w;
                }
            }
        }
    }

    uint32_t out_beg = 0u, out_end = 0u;
    if (sg.tile_off != nullptr) {
        uint32_t tile_idx = n_local >> 4;
        out_beg = __ldg(sg.tile_off + tile_idx);
        out_end = __ldg(sg.tile_off + tile_idx + 1u);
    }

    uint32_t r0 = tid * 2u;
    uint32_t r1 = r0 + 1u;
    if (out_beg < out_end) {
        // Wave 16B: Zero-extra-SMEM (SHARED:5120!), row-parallel, zero-bank-conflict fused CSR epilogue.
        // Distributes ALL 256 threads across `(oi, r)` pairs via power-of-2 bit-shift (`r_shift` in 0..4):
        // - For `out_cnt=15, m_rows=16`: 240 threads run in ONE parallel wave (1 load + 1 bank-free atomicAdd)
        //   instead of 15 threads doing 16 serial L2-stalling loads (~23.5 us -> ~2 us!).
        // - For spike tiles (`out_cnt >= 64`): per-warp slice reusing `s_red` (<= 2 passes of 8 rows)
        //   eliminates cross-warp atomic contention with +0 bytes extra SMEM!
        if (kw > 1u) __syncthreads();
        float* s_out = reinterpret_cast<float*>(&s_red[0][0]);
        uint32_t out_cnt = out_end - out_beg;
        if (out_cnt < 64u) {
            uint32_t n_clr = m_rows * 16u;
            for (uint32_t i = threadIdx.x; i < n_clr; i += blockDim.x) {
                s_out[i] = 0.0f;
            }
            __syncthreads();
            uint32_t r_shift = (m_rows <= 1u) ? 0u : (m_rows <= 2u) ? 1u : (m_rows <= 4u) ? 2u : (m_rows <= 8u) ? 3u : 4u;
            uint32_t r_mask = (1u << r_shift) - 1u;
            uint32_t r = threadIdx.x & r_mask;
            uint32_t oi_stride = blockDim.x >> r_shift;
            if (r < m_rows) {
                const float* xr_base = sg.x + static_cast<size_t>(r) * sg.k_cols;
                float* s_row = s_out + r * 16u;
                #pragma unroll 1
                for (uint32_t oi = out_beg + (threadIdx.x >> r_shift); oi < out_end; oi += oi_stride) {
                    uint32_t rc = __ldg(sg.out_rc + oi);
                    uint32_t lrow = rc >> 28;
                    float wv = __uint_as_float(static_cast<uint32_t>(__ldg(sg.out_val + oi)) << 16);
                    float xv = pico12_round_bf16(__ldg(xr_base + (rc & 0x0FFFFFFFu)));
                    atomicAdd(&s_row[lrow], xv * wv);
                }
            }
            __syncthreads();
            if (warp != 0u) return;
            if (r0 < m_rows) {
                if (blo) d0 += s_out[r0 * 16u + g];
                if (bhi) d2 += s_out[r0 * 16u + g + 8u];
            }
            if (r1 < m_rows) {
                if (blo) d1 += s_out[r1 * 16u + g];
                if (bhi) d3 += s_out[r1 * 16u + g + 8u];
            }
            if constexpr (ALLOW_16) {
                if (m_rows > 8u) {
                    uint32_t r2 = r0 + 8u;
                    uint32_t r3 = r1 + 8u;
                    if (r2 < m_rows) {
                        if (blo) e0 += s_out[r2 * 16u + g];
                        if (bhi) e2 += s_out[r2 * 16u + g + 8u];
                    }
                    if (r3 < m_rows) {
                        if (blo) e1 += s_out[r3 * 16u + g];
                        if (bhi) e3 += s_out[r3 * 16u + g + 8u];
                    }
                }
            }
        } else {
            // Reuses `s_red[8][32]` = 1024 floats (kw <= 8, 8 rows x 16 cols/warp = 128 floats/warp).
            uint32_t n_passes = (m_rows > 8u) ? 2u : 1u;
            for (uint32_t pass = 0u; pass < n_passes; ++pass) {
                uint32_t r_base = pass * 8u;
                uint32_t r_cnt = (m_rows > r_base + 8u) ? 8u : (m_rows - r_base);
                uint32_t stride_w_out = r_cnt * 16u;
                uint32_t n_clr = kw * stride_w_out;
                for (uint32_t i = threadIdx.x; i < n_clr; i += blockDim.x) {
                    s_out[i] = 0.0f;
                }
                __syncthreads();
                float* sw = s_out + warp * stride_w_out;
                uint32_t r_shift = (r_cnt <= 1u) ? 0u : (r_cnt <= 2u) ? 1u : (r_cnt <= 4u) ? 2u : 3u;
                uint32_t rr = l & ((1u << r_shift) - 1u);
                uint32_t oi_step_w = 32u >> r_shift;
                uint32_t oi_base_w = out_beg + warp * ((out_cnt + kw - 1u) / kw);
                uint32_t oi_end_w = oi_base_w + ((out_cnt + kw - 1u) / kw);
                if (oi_end_w > out_end) oi_end_w = out_end;
                if (rr < r_cnt) {
                    const float* xr_base = sg.x + static_cast<size_t>(r_base + rr) * sg.k_cols;
                    float* s_row = sw + rr * 16u;
                    #pragma unroll 1
                    for (uint32_t oi = oi_base_w + (l >> r_shift); oi < oi_end_w; oi += oi_step_w) {
                        uint32_t rc = __ldg(sg.out_rc + oi);
                        uint32_t lrow = rc >> 28;
                        float wv = __uint_as_float(static_cast<uint32_t>(__ldg(sg.out_val + oi)) << 16);
                        float xv = pico12_round_bf16(__ldg(xr_base + (rc & 0x0FFFFFFFu)));
                        atomicAdd(&s_row[lrow], xv * wv);
                    }
                }
                __syncthreads();
                if (warp == 0u) {
                    auto sum_w = [&](uint32_t r_i, uint32_t lr) -> float {
                        float acc = 0.0f;
                        for (uint32_t w = 0u; w < kw; ++w) {
                            acc += s_out[w * stride_w_out + r_i * 16u + lr];
                        }
                        return acc;
                    };
                    if (pass == 0u) {
                        if (r0 < r_cnt) {
                            if (blo) d0 += sum_w(r0, g);
                            if (bhi) d2 += sum_w(r0, g + 8u);
                        }
                        if (r1 < r_cnt) {
                            if (blo) d1 += sum_w(r1, g);
                            if (bhi) d3 += sum_w(r1, g + 8u);
                        }
                    } else if constexpr (ALLOW_16) {
                        if (r0 < r_cnt) {
                            if (blo) e0 += sum_w(r0, g);
                            if (bhi) e2 += sum_w(r0, g + 8u);
                        }
                        if (r1 < r_cnt) {
                            if (blo) e1 += sum_w(r1, g);
                            if (bhi) e3 += sum_w(r1, g + 8u);
                        }
                    }
                }
                if (pass + 1u < n_passes) __syncthreads();
            }
            if (warp != 0u) return;
        }
    } else if (warp != 0u) {
        return;
    }

    if (r0 < m_rows) {
        float* yr = sg.y + static_cast<size_t>(r0) * sg.n_rows;
        if (blo) yr[nl] = d0;
        if (bhi) yr[nh] = d2;
    }
    if (r1 < m_rows) {
        float* yr = sg.y + static_cast<size_t>(r1) * sg.n_rows;
        if (blo) yr[nl] = d1;
        if (bhi) yr[nh] = d3;
    }
    if constexpr (ALLOW_16) {
        if (m_rows > 8u) {
            uint32_t r2 = r0 + 8u;
            uint32_t r3 = r1 + 8u;
            if (r2 < m_rows) {
                float* yr = sg.y + static_cast<size_t>(r2) * sg.n_rows;
                if (blo) yr[nl] = e0;
                if (bhi) yr[nh] = e2;
            }
            if (r3 < m_rows) {
                float* yr = sg.y + static_cast<size_t>(r3) * sg.n_rows;
                if (blo) yr[nl] = e1;
                if (bhi) yr[nh] = e3;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_gemv_multi_bf16_pico12_wmma_n16_sk(Pico12MultiArgs a, uint32_t m_rows) {
    gemv_multi_bf16_pico12_wmma_n16_sk_body<false, false, false>(a, m_rows);
}
extern "C" __global__ __launch_bounds__(256, 2) void smalltide_gemv_multi_bf16_pico12_wmma_n16_sk_r16(Pico12MultiArgs a, uint32_t m_rows) {
    gemv_multi_bf16_pico12_wmma_n16_sk_body<false, true, false>(a, m_rows);
}
extern "C" __global__ __launch_bounds__(256, 2) void smalltide_gemv_multi_bf16_pico12_wmma_n16_sk_l2s(Pico12MultiArgs a, uint32_t m_rows) {
    gemv_multi_bf16_pico12_wmma_n16_sk_body<true, false, false>(a, m_rows);
}
extern "C" __global__ __launch_bounds__(256, 2) void smalltide_gemv_multi_bf16_pico12_wmma_n16_sk_l2s_r16(Pico12MultiArgs a, uint32_t m_rows) {
    gemv_multi_bf16_pico12_wmma_n16_sk_body<true, true, false>(a, m_rows);
}
extern "C" __global__ __launch_bounds__(256, 2) void smalltide_gemv_multi_bf16_pico12_2pal_wmma_n16_sk_l2s(Pico12MultiArgs a, uint32_t m_rows) {
    gemv_multi_bf16_pico12_wmma_n16_sk_body<true, false, true>(a, m_rows);
}
extern "C" __global__ __launch_bounds__(256, 2) void smalltide_gemv_multi_bf16_pico12_2pal_wmma_n16_sk_l2s_r16(Pico12MultiArgs a, uint32_t m_rows) {
    gemv_multi_bf16_pico12_wmma_n16_sk_body<true, true, true>(a, m_rows);
}

// ===========================================================================
// Wave 15B-1: Lossless 0-ULP 2-Branch Beam Tree-MTP Kernels (m_rows <= 8)
// ===========================================================================
// Tree layout:
//   Row 0:                        anchor token a0
//   Rows 1 .. branch_split - 1:   Branch A (Top-1 chain: 0 -> 1 -> 2 -> ...)
//   Rows branch_split .. m - 1:   Branch B (Top-2 chain: 0 -> branch_split -> ...)

// 1a. 2-branch beam tree causal depthwise conv1d (k=4, d=1) + SiLU.
// Grid: ((conv_dim + 255)/256, 1, 1), Block: 256.
// Exact bit-for-bit match to looping `smalltide_qwen4_gdn_conv1d_silu_f32` per branch.
extern "C" __global__ void smalltide_nemochonk_gdn_conv1d_silu_tree_f32(
    float* __restrict__ qkv_inout,
    const float* conv_state_in,
    float* conv_state_out_a,
    float* __restrict__ conv_hist_out,
    const float* __restrict__ conv_w,
    uint32_t conv_dim,
    uint32_t m_rows,
    uint32_t branch_split
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim || m_rows == 0u) return;

    float4 w = reinterpret_cast<const float4*>(conv_w)[c];
    st_pdl_wait();

    float h0 = conv_state_in[0u * conv_dim + c];
    float h1 = conv_state_in[1u * conv_dim + c];
    float h2 = conv_state_in[2u * conv_dim + c];
    if (conv_hist_out != nullptr) {
        conv_hist_out[0u * conv_dim + c] = h0;
        conv_hist_out[1u * conv_dim + c] = h1;
        conv_hist_out[2u * conv_dim + c] = h2;
    }

    // Row 0: anchor token a0
    {
        float xv = qkv_inout[c];
        if (conv_hist_out != nullptr) conv_hist_out[3u * conv_dim + c] = xv;
        float y = fmaf(h0, w.x, fmaf(h1, w.y, fmaf(h2, w.z, xv * w.w)));
        qkv_inout[c] = y / (1.0f + expf(-y));
        h0 = h1;
        h1 = h2;
        h2 = xv;
    }
    float a_h0 = h0;
    float a_h1 = h1;
    float a_h2 = h2;

    uint32_t a_end = (branch_split < m_rows) ? branch_split : m_rows;
    if (a_end < 1u) a_end = 1u;

    // Branch A: rows 1 .. a_end - 1
    for (uint32_t r = 1u; r < a_end; ++r) {
        size_t off = static_cast<size_t>(r) * conv_dim + c;
        float xv = qkv_inout[off];
        if (conv_hist_out != nullptr) conv_hist_out[static_cast<size_t>(3u + r) * conv_dim + c] = xv;
        float y = fmaf(h0, w.x, fmaf(h1, w.y, fmaf(h2, w.z, xv * w.w)));
        qkv_inout[off] = y / (1.0f + expf(-y));
        h0 = h1;
        h1 = h2;
        h2 = xv;
    }
    if (conv_state_out_a != nullptr) {
        conv_state_out_a[0u * conv_dim + c] = h0;
        conv_state_out_a[1u * conv_dim + c] = h1;
        conv_state_out_a[2u * conv_dim + c] = h2;
    }

    // Branch B: rows branch_split .. m_rows - 1 (resets to anchor state from 3 registers)
    h0 = a_h0;
    h1 = a_h1;
    h2 = a_h2;
    for (uint32_t r = a_end; r < m_rows; ++r) {
        size_t off = static_cast<size_t>(r) * conv_dim + c;
        float xv = qkv_inout[off];
        if (conv_hist_out != nullptr) conv_hist_out[static_cast<size_t>(3u + r) * conv_dim + c] = xv;
        float y = fmaf(h0, w.x, fmaf(h1, w.y, fmaf(h2, w.z, xv * w.w)));
        qkv_inout[off] = y / (1.0f + expf(-y));
        h0 = h1;
        h1 = h2;
        h2 = xv;
    }
}

// 1b. Reconstructs exact post-commit 3-row conv state `[3, conv_dim]` from `conv_hist`.
// Grid: ((conv_dim + 255)/256, 1, 1), Block: 256.
// `win_branch`: 0 = Branch A, 1 = Branch B. `acc_drafts`: accepted drafts after anchor a0.
extern "C" __global__ void smalltide_nemochonk_gdn_conv1d_commit_tree_f32(
    float* __restrict__ conv_state_out,
    const float* __restrict__ conv_hist,
    uint32_t conv_dim,
    uint32_t win_branch,
    uint32_t acc_drafts,
    uint32_t branch_split
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    st_pdl_wait();

    #pragma unroll
    for (uint32_t j = 0u; j < 3u; ++j) {
        uint32_t t = 1u + acc_drafts + j;
        uint32_t hist_row = (t < 4u || win_branch == 0u) ? t : (branch_split + t - 1u);
        conv_state_out[static_cast<size_t>(j) * conv_dim + c] =
            conv_hist[static_cast<size_t>(hist_row) * conv_dim + c];
    }
}

// 2a. 2-branch beam tree GDP recurrence (H=24, P=3, Dk=128, Dv=64).
// Grid: (num_heads, 8, 1), Block: 64 (exact same thread layout as `smalltide_nemochonk_gdp_recurrent_f32`).
extern "C" __global__ void smalltide_nemochonk_gdp_recurrent_tree_f32(
    float* __restrict__ out,
    const float* state_in,
    float* state_anchor_out,
    float* state_out_a,
    const float* qkv,
    const float* a_in,
    const float* b_in,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* verify_qkv,
    float* verify_a,
    float* verify_b,
    uint32_t num_heads,
    uint32_t num_householder,
    float decay_lower_bound,
    uint32_t m_rows,
    uint32_t branch_split
) {
    uint32_t h = blockIdx.x;
    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t v0 = blockIdx.y * 8u + wid * 4u;
    if (h >= num_heads || v0 + 3u >= 64u || m_rows == 0u) return;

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

    auto run_row = [&](uint32_t t) {
        const float* tok_qkv = qkv + static_cast<size_t>(t) * qkv_stride;
        nc_gdp_step_block(
            s0, s1, s2, s3,
            tok_qkv,
            a_in + static_cast<size_t>(t) * num_heads,
            b_in + static_cast<size_t>(t) * b_stride,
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
    };

    // Row 0: anchor token a0 -> persist S_anchor (hot in L1/L2)
    run_row(0u);
    float4* sanc4 = reinterpret_cast<float4*>(state_anchor_out);
    sanc4[(head_v0 + 0u) * 32u + lane] = s0;
    sanc4[(head_v0 + 1u) * 32u + lane] = s1;
    sanc4[(head_v0 + 2u) * 32u + lane] = s2;
    sanc4[(head_v0 + 3u) * 32u + lane] = s3;

    uint32_t a_end = (branch_split < m_rows) ? branch_split : m_rows;
    if (a_end < 1u) a_end = 1u;

    // Branch A: rows 1 .. a_end - 1 -> persist final Branch A state
    for (uint32_t t = 1u; t < a_end; ++t) {
        run_row(t);
    }
    if (state_out_a != nullptr) {
        float4* sout4 = reinterpret_cast<float4*>(state_out_a);
        st_st_cs_f4(sout4 + (head_v0 + 0u) * 32u + lane, s0);
        st_st_cs_f4(sout4 + (head_v0 + 1u) * 32u + lane, s1);
        st_st_cs_f4(sout4 + (head_v0 + 2u) * 32u + lane, s2);
        st_st_cs_f4(sout4 + (head_v0 + 3u) * 32u + lane, s3);
    }

    // Branch B: rows branch_split .. m_rows - 1 (reloads S_anchor from L1/L2)
    if (a_end < m_rows) {
        s0 = sanc4[(head_v0 + 0u) * 32u + lane];
        s1 = sanc4[(head_v0 + 1u) * 32u + lane];
        s2 = sanc4[(head_v0 + 2u) * 32u + lane];
        s3 = sanc4[(head_v0 + 3u) * 32u + lane];
        for (uint32_t t = a_end; t < m_rows; ++t) {
            run_row(t);
        }
    }

    // Collaboratively save verify_qkv / verify_a / verify_b for rollback (zero extra launch).
    size_t gtid = (static_cast<size_t>(blockIdx.x) * gridDim.y + blockIdx.y) * blockDim.x + threadIdx.x;
    size_t gstride = static_cast<size_t>(gridDim.x) * gridDim.y * blockDim.x;
    if (verify_qkv != nullptr && verify_qkv != qkv) {
        size_t total = static_cast<size_t>(m_rows) * qkv_stride;
        bool aligned16 = ((total & 3u) == 0u)
            && (((reinterpret_cast<uintptr_t>(qkv) | reinterpret_cast<uintptr_t>(verify_qkv)) & 15u) == 0u);
        if (aligned16) {
            size_t n4 = total >> 2;
            const float4* src4 = reinterpret_cast<const float4*>(qkv);
            float4* dst4 = reinterpret_cast<float4*>(verify_qkv);
            for (size_t i = gtid; i < n4; i += gstride) dst4[i] = src4[i];
        } else {
            for (size_t i = gtid; i < total; i += gstride) verify_qkv[i] = qkv[i];
        }
    }
    if (verify_a != nullptr && verify_a != a_in) {
        size_t total = static_cast<size_t>(m_rows) * num_heads;
        for (size_t i = gtid; i < total; i += gstride) verify_a[i] = a_in[i];
    }
    if (verify_b != nullptr && verify_b != b_in) {
        size_t total = static_cast<size_t>(m_rows) * b_stride;
        for (size_t i = gtid; i < total; i += gstride) verify_b[i] = b_in[i];
    }
}

struct GdpTreeCommitArgs {
    uint64_t state_anchor[32];
    uint64_t state_dst[32];
    uint64_t qkv[32];
    uint64_t a_raw[32];
    uint64_t b_raw[32];
    uint64_t a_log[32];
    uint64_t dt_bias[32];
    uint32_t n_layers;
    uint32_t _pad;
};

// 2b. Batched GDP tree commit across up to 32 layers in ONE launch.
// Grid: (num_heads, 4, n_layers), Block: 128.
// Replays `n_steps` rows starting at `start_row` from `state_anchor[li]` into `state_dst[li]`.
extern "C" __global__ void smalltide_nemochonk_gdp_recurrent_tree_commit_batch_f32(
    GdpTreeCommitArgs a,
    uint32_t num_heads,
    uint32_t num_householder,
    float decay_lower_bound,
    uint32_t start_row,
    uint32_t n_steps
) {
    uint32_t h = blockIdx.x;
    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t v0 = blockIdx.y * 16u + wid * 4u;
    uint32_t li = blockIdx.z;
    if (li >= a.n_layers || h >= num_heads || v0 + 3u >= 64u) return;
    st_pdl_wait();

    const float4* sa4 = reinterpret_cast<const float4*>(a.state_anchor[li]);
    float4* sd4 = reinterpret_cast<float4*>(a.state_dst[li]);
    const float* qkv_conv = reinterpret_cast<const float*>(a.qkv[li]);
    const float* a_raw = reinterpret_cast<const float*>(a.a_raw[li]);
    const float* b_raw = reinterpret_cast<const float*>(a.b_raw[li]);
    const float* a_log = reinterpret_cast<const float*>(a.a_log[li]);
    const float* dt_bias = reinterpret_cast<const float*>(a.dt_bias[li]);

    size_t head_v0 = static_cast<size_t>(h) * 64u + v0;
    float4 s0 = st_ld_cs_f4(sa4 + (head_v0 + 0u) * 32u + lane);
    float4 s1 = st_ld_cs_f4(sa4 + (head_v0 + 1u) * 32u + lane);
    float4 s2 = st_ld_cs_f4(sa4 + (head_v0 + 2u) * 32u + lane);
    float4 s3 = st_ld_cs_f4(sa4 + (head_v0 + 3u) * 32u + lane);

    if (n_steps > 0u) {
        float a_log_exp = expf(a_log[h]);
        float dt_b = dt_bias[h];

        size_t k_off_base = static_cast<size_t>(num_heads) * 128u;
        size_t v_off_base = k_off_base + static_cast<size_t>(num_heads) * num_householder * 128u;
        size_t qkv_stride = v_off_base + static_cast<size_t>(num_heads) * num_householder * 64u;
        size_t b_stride = static_cast<size_t>(num_heads) * num_householder;

        for (uint32_t s = 0u; s < n_steps; ++s) {
            uint32_t t = start_row + s;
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
    }

    st_st_cs_f4(sd4 + (head_v0 + 0u) * 32u + lane, s0);
    st_st_cs_f4(sd4 + (head_v0 + 1u) * 32u + lane, s1);
    st_st_cs_f4(sd4 + (head_v0 + 2u) * 32u + lane, s2);
    st_st_cs_f4(sd4 + (head_v0 + 3u) * 32u + lane, s3);
}

// 3a. 2-branch beam tree FP8-KV Sparse/Dense NoPE MQA Attention (`rows <= 8`).
// `(tree_mask_packed >> (r * 8)) & 0xFF` gives the 8-bit visibility mask over `[pos0 .. pos0 + rows)`.
// Reuses `smalltide_nemochonk_dsa_mqa_attn_reduce_f32` unchanged.
// Grid: (rows, n_q_heads / 16, num_splits), Block: 128.
extern "C" __global__ void smalltide_nemochonk_dsa_mqa_attn_wmma_tree_f32(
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
    uint32_t num_splits,
    uint64_t tree_mask_packed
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

    uint32_t row_mask = static_cast<uint32_t>((tree_mask_packed >> (r * 8u)) & 0xFFull);
    bool is_sparse = (topk_indices != nullptr) && ((pos0 + r + 1u) > topk);
    uint32_t n_keys = is_sparse ? topk : (pos0 + rows);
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

    __shared__ __align__(16) uint16_t s_kv[2][32][256 + 8];
    __shared__ uint32_t s_phys[32];
    __shared__ float s_ksc[32];
    __shared__ float s_part[4][16][32];
    __shared__ uint16_t s_p[16][32 + 8];
    __shared__ float s_rmax[16];
    __shared__ float s_rsum[16];
    __shared__ float s_alpha[16];

    uint32_t k_off_lo = t_grp << 1;
    uint32_t k_off_hi = k_off_lo + 8u;
    uint32_t sc_c0 = t_grp << 1;
    uint32_t sc_c1 = sc_c0 + 1u;
    uint32_t sc_c2 = sc_c0 + 8u;
    uint32_t sc_c3 = sc_c2 + 1u;

    uint32_t qa[4][4];
    {
        uint32_t q_row_lo = h_base + g;
        uint32_t q_row_hi = q_row_lo + 8u;
        const float* q_lo_ptr = (q_row_lo < n_q_heads) ? (q + (static_cast<size_t>(r) * n_q_heads + q_row_lo) * 256u) : nullptr;
        const float* q_hi_ptr = (q_row_hi < n_q_heads) ? (q + (static_cast<size_t>(r) * n_q_heads + q_row_hi) * 256u) : nullptr;
        auto load_f16x2 = [&](const float* p, uint32_t col) -> uint32_t {
            if (!p) return 0u;
            float2 v = __ldg(reinterpret_cast<const float2*>(p + col));
            return pack_f16x2_rn(fminf(fmaxf(v.x, -65504.0f), 65504.0f), fminf(fmaxf(v.y, -65504.0f), 65504.0f));
        };
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            uint32_t kl = d_base + (ks << 4) + k_off_lo;
            uint32_t kh = d_base + (ks << 4) + k_off_hi;
            qa[ks][0] = load_f16x2(q_lo_ptr, kl);
            qa[ks][1] = load_f16x2(q_hi_ptr, kl);
            qa[ks][2] = load_f16x2(q_lo_ptr, kh);
            qa[ks][3] = load_f16x2(q_hi_ptr, kh);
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

    uint32_t kv_row = tid >> 2;
    uint32_t kv_col0 = (tid & 3u) * 64u;
    uint32_t ld_mat = lane >> 3;
    uint32_t ld_row = lane & 7u;
    uint32_t ldm_k_r = (ld_mat >> 1) * 8u + ld_row;
    uint32_t ldm_k_c = (ld_mat & 1u) * 8u;
    uint32_t ldm_v_r = (ld_mat & 1u) * 8u + ld_row;
    uint32_t ldm_v_c = (ld_mat >> 1) * 8u;

    for (uint32_t kt = tile_start; kt < tile_end; ++kt) {
        uint32_t i0 = kt << 5;
        uint32_t kv_ki = i0 + kv_row;
        uint32_t phys = 0xFFFFFFFFu;
        float ksc_r = 0.0f;
        float vsc_r = 0.0f;
        if (kv_ki < n_keys) {
            uint32_t kv_pos = is_sparse ? topk_row[kv_ki] : kv_ki;
            bool vis = (kv_pos < pos0)
                || (((kv_pos - pos0) < 8u) && (((row_mask >> (kv_pos - pos0)) & 1u) != 0u));
            if (vis) {
                phys = nc_kv_phys(page_table, kv_pos);
                ksc_r = __ldg(k_scales + phys);
                vsc_r = __ldg(v_scales + phys);
            }
        }
        if ((tid & 3u) == 0u) {
            s_phys[kv_row] = phys;
            s_ksc[kv_row] = ksc_r;
        }

        uint4 v_raw[4];
        {
            uint2* dst2 = reinterpret_cast<uint2*>(&s_kv[0][kv_row][kv_col0]);
            if (phys == 0xFFFFFFFFu) {
                uint2 z = make_uint2(0u, 0u);
                #pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) dst2[i] = z;
            } else {
                const uint4* ksrc4 = reinterpret_cast<const uint4*>(k_cache + static_cast<size_t>(phys) * 256u + kv_col0);
                const uint4* vsrc4 = reinterpret_cast<const uint4*>(v_cache + static_cast<size_t>(phys) * 256u + kv_col0);
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) v_raw[i] = __ldg(vsrc4 + i);
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    uint4 w = __ldg(ksrc4 + i);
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

        MmaTile16x16 s_tile0 = mma_zero();
        MmaTile16x16 s_tile1 = mma_zero();
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            uint32_t col = d_base + (ks << 4) + ldm_k_c;
            uint32_t b0_lo0, b1_lo0, b0_hi0, b1_hi0;
            nc_ldmatrix_x4(b0_lo0, b1_lo0, b0_hi0, b1_hi0, &s_kv[0][ldm_k_r][col]);
            st_mma_16x16x16_f16(s_tile0, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3],
                                b0_lo0, b1_lo0, b0_hi0, b1_hi0);

            uint32_t b0_lo1, b1_lo1, b0_hi1, b1_hi1;
            nc_ldmatrix_x4(b0_lo1, b1_lo1, b0_hi1, b1_hi1, &s_kv[0][16u + ldm_k_r][col]);
            st_mma_16x16x16_f16(s_tile1, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3],
                                b0_lo1, b1_lo1, b0_hi1, b1_hi1);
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

        {
            uint2* dst2 = reinterpret_cast<uint2*>(&s_kv[1][kv_row][kv_col0]);
            if (phys == 0xFFFFFFFFu) {
                uint2 z = make_uint2(0u, 0u);
                #pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) dst2[i] = z;
            } else {
                half2 hvsc = __float2half2_rn(vsc_r);
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    uint32_t ww[4] = {v_raw[i].x, v_raw[i].y, v_raw[i].z, v_raw[i].w};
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

        float al_a = s_alpha[g];
        float al_b = s_alpha[g + 8u];
        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            o_acc[nt].v[0] *= al_a; o_acc[nt].v[1] *= al_a; o_acc[nt].v[4] *= al_a; o_acc[nt].v[5] *= al_a;
            o_acc[nt].v[2] *= al_b; o_acc[nt].v[3] *= al_b; o_acc[nt].v[6] *= al_b; o_acc[nt].v[7] *= al_b;
        }
        for (uint32_t kp = 0u; kp < 32u; kp += 16u) {
            uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[g][kp + k_off_lo]);
            uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8u][kp + k_off_lo]);
            uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[g][kp + k_off_hi]);
            uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8u][kp + k_off_hi]);
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                uint32_t col_base = d_base + (nt << 4);
                uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
                nc_ldmatrix_x4_trans(b0_lo, b1_lo, b0_hi, b1_hi, &s_kv[1][kp + ldm_v_r][col_base + ldm_v_c]);
                st_mma_16x16x16_f16(o_acc[nt], pa0, pa1, pa2, pa3, b0_lo, b1_lo, b0_hi, b1_hi);
            }
        }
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

// 3b. 2-branch beam tree native BF16-KV Sparse/Dense NoPE MQA Attention (`rows <= 8`).
// Reuses `smalltide_nemochonk_dsa_mqa_attn_reduce_f32` unchanged.
// Grid: (rows, n_q_heads / 16, num_splits), Block: 128.
extern "C" __global__ void smalltide_nemochonk_dsa_mqa_attn_wmma_tree_bf16_f32(
    float* __restrict__ out,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const float* __restrict__ q,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const uint32_t* __restrict__ page_table,
    const uint32_t* __restrict__ topk_indices,
    uint32_t n_q_heads,
    uint32_t pos0,
    uint32_t rows,
    uint32_t topk,
    uint32_t num_splits,
    uint64_t tree_mask_packed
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

    uint32_t row_mask = static_cast<uint32_t>((tree_mask_packed >> (r * 8u)) & 0xFFull);
    bool is_sparse = (topk_indices != nullptr) && ((pos0 + r + 1u) > topk);
    uint32_t n_keys = is_sparse ? topk : (pos0 + rows);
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

    __shared__ __align__(16) uint16_t s_kv[2][32][256 + 8];
    __shared__ uint32_t s_phys[32];
    __shared__ float s_part[4][16][32];
    __shared__ uint16_t s_p[16][32 + 8];
    __shared__ float s_rmax[16];
    __shared__ float s_rsum[16];
    __shared__ float s_alpha[16];

    uint32_t k_off_lo = t_grp << 1;
    uint32_t k_off_hi = k_off_lo + 8u;
    uint32_t sc_c0 = t_grp << 1;
    uint32_t sc_c1 = sc_c0 + 1u;
    uint32_t sc_c2 = sc_c0 + 8u;
    uint32_t sc_c3 = sc_c2 + 1u;

    uint32_t qa[4][4];
    {
        uint32_t q_row_lo = h_base + g;
        uint32_t q_row_hi = q_row_lo + 8u;
        const float* q_lo_ptr = (q_row_lo < n_q_heads) ? (q + (static_cast<size_t>(r) * n_q_heads + q_row_lo) * 256u) : nullptr;
        const float* q_hi_ptr = (q_row_hi < n_q_heads) ? (q + (static_cast<size_t>(r) * n_q_heads + q_row_hi) * 256u) : nullptr;
        auto load_bf16x2 = [&](const float* p, uint32_t col) -> uint32_t {
            if (!p) return 0u;
            float2 v = __ldg(reinterpret_cast<const float2*>(p + col));
            return pack_bf16x2_rne(v.x, v.y);
        };
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            uint32_t kl = d_base + (ks << 4) + k_off_lo;
            uint32_t kh = d_base + (ks << 4) + k_off_hi;
            qa[ks][0] = load_bf16x2(q_lo_ptr, kl);
            qa[ks][1] = load_bf16x2(q_hi_ptr, kl);
            qa[ks][2] = load_bf16x2(q_lo_ptr, kh);
            qa[ks][3] = load_bf16x2(q_hi_ptr, kh);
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

    uint32_t kv_row = tid >> 2;
    uint32_t kv_col0 = (tid & 3u) * 64u;
    uint32_t ld_mat = lane >> 3;
    uint32_t ld_row = lane & 7u;
    uint32_t ldm_k_r = (ld_mat >> 1) * 8u + ld_row;
    uint32_t ldm_k_c = (ld_mat & 1u) * 8u;
    uint32_t ldm_v_r = (ld_mat & 1u) * 8u + ld_row;
    uint32_t ldm_v_c = (ld_mat >> 1) * 8u;

    for (uint32_t kt = tile_start; kt < tile_end; ++kt) {
        uint32_t i0 = kt << 5;
        uint32_t kv_ki = i0 + kv_row;
        uint32_t phys = 0xFFFFFFFFu;
        if (kv_ki < n_keys) {
            uint32_t kv_pos = is_sparse ? topk_row[kv_ki] : kv_ki;
            bool vis = (kv_pos < pos0)
                || (((kv_pos - pos0) < 8u) && (((row_mask >> (kv_pos - pos0)) & 1u) != 0u));
            if (vis) {
                phys = nc_kv_phys(page_table, kv_pos);
            }
        }
        if ((tid & 3u) == 0u) {
            s_phys[kv_row] = phys;
        }

        {
            uint4* dst4 = reinterpret_cast<uint4*>(&s_kv[0][kv_row][kv_col0]);
            if (phys == 0xFFFFFFFFu) {
                uint4 z = make_uint4(0u, 0u, 0u, 0u);
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) dst4[i] = z;
            } else {
                const uint4* ksrc4 = reinterpret_cast<const uint4*>(k_cache + static_cast<size_t>(phys) * 256u + kv_col0);
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) dst4[i] = __ldg(ksrc4 + i);
            }
        }
        __syncthreads();

        MmaTile16x16 s_tile0 = mma_zero();
        MmaTile16x16 s_tile1 = mma_zero();
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            uint32_t col = d_base + (ks << 4) + ldm_k_c;
            uint32_t b0_lo0, b1_lo0, b0_hi0, b1_hi0;
            nc_ldmatrix_x4(b0_lo0, b1_lo0, b0_hi0, b1_hi0, &s_kv[0][ldm_k_r][col]);
            st_mma_16x16x16_bf16(s_tile0, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3],
                                 b0_lo0, b1_lo0, b0_hi0, b1_hi0);

            uint32_t b0_lo1, b1_lo1, b0_hi1, b1_hi1;
            nc_ldmatrix_x4(b0_lo1, b1_lo1, b0_hi1, b1_hi1, &s_kv[0][16u + ldm_k_r][col]);
            st_mma_16x16x16_bf16(s_tile1, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3],
                                 b0_lo1, b1_lo1, b0_hi1, b1_hi1);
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

        {
            uint4* dst4 = reinterpret_cast<uint4*>(&s_kv[1][kv_row][kv_col0]);
            if (phys == 0xFFFFFFFFu) {
                uint4 z = make_uint4(0u, 0u, 0u, 0u);
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) dst4[i] = z;
            } else {
                const uint4* vsrc4 = reinterpret_cast<const uint4*>(v_cache + static_cast<size_t>(phys) * 256u + kv_col0);
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) dst4[i] = __ldg(vsrc4 + i);
            }
        }
        __syncthreads();

        {
            uint32_t h_base_w = wid * 4u;
            bool valid_k = (s_phys[lane] != 0xFFFFFFFFu);
            #pragma unroll
            for (uint32_t hi = 0u; hi < 4u; ++hi) {
                uint32_t hq = h_base_w + hi;
                float s = -3.4028234e38f;
                if (valid_k) {
                    float raw = s_part[0][hq][lane] + s_part[1][hq][lane] + s_part[2][hq][lane] + s_part[3][hq][lane];
                    s = raw * 0.0625f;
                }
                float tile_max = nc_wave32_max(s);
                float old_max = s_rmax[hq];
                float new_max = fmaxf(old_max, tile_max);
                float alpha = (old_max > -1e37f) ? expf(old_max - new_max) : 0.0f;
                float p = (s > -1e37f) ? expf(s - new_max) : 0.0f;
                float rsum = wave32_sum(p);
                s_p[hq][lane] = f32_to_bf16_rne(p);
                if (lane == 0u) {
                    s_rmax[hq] = new_max;
                    s_rsum[hq] = fmaf(s_rsum[hq], alpha, rsum);
                    s_alpha[hq] = alpha;
                }
            }
        }
        __syncthreads();

        float al_a = s_alpha[g];
        float al_b = s_alpha[g + 8u];
        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            o_acc[nt].v[0] *= al_a; o_acc[nt].v[1] *= al_a; o_acc[nt].v[4] *= al_a; o_acc[nt].v[5] *= al_a;
            o_acc[nt].v[2] *= al_b; o_acc[nt].v[3] *= al_b; o_acc[nt].v[6] *= al_b; o_acc[nt].v[7] *= al_b;
        }
        for (uint32_t kp = 0u; kp < 32u; kp += 16u) {
            uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[g][kp + k_off_lo]);
            uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8u][kp + k_off_lo]);
            uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[g][kp + k_off_hi]);
            uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8u][kp + k_off_hi]);
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                uint32_t col_base = d_base + (nt << 4);
                uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
                nc_ldmatrix_x4_trans(b0_lo, b1_lo, b0_hi, b1_hi, &s_kv[1][kp + ldm_v_r][col_base + ldm_v_c]);
                st_mma_16x16x16_bf16(o_acc[nt], pa0, pa1, pa2, pa3, b0_lo, b1_lo, b0_hi, b1_hi);
            }
        }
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

// 4a. Compact accepted Branch B FP8 KV (+ optional FP8 indexer K) entries down to `[pos0 + 1 .. +n_copy)`.
// Grid: (1, 1, 1), Block: 64. Sequential forward copy with `__syncthreads()` is overlap-safe for any `branch_split >= 2`.
extern "C" __global__ void smalltide_nemochonk_dsa_kv_compact_f32(
    uint8_t* k_cache,
    float* k_scales,
    uint8_t* v_cache,
    float* v_scales,
    uint8_t* ik_cache,
    float* ik_scales,
    const uint32_t* __restrict__ page_table,
    uint32_t pos0,
    uint32_t branch_split,
    uint32_t n_copy
) {
    uint32_t tid = threadIdx.x;
    if (tid >= 64u || n_copy == 0u || branch_split <= 1u) return;
    st_pdl_wait();

    for (uint32_t i = 0u; i < n_copy; ++i) {
        uint32_t src_phys = nc_kv_phys(page_table, pos0 + branch_split + i);
        uint32_t dst_phys = nc_kv_phys(page_table, pos0 + 1u + i);
        if (tid < 16u) {
            uint4 kv = reinterpret_cast<const uint4*>(k_cache + static_cast<size_t>(src_phys) * 256u)[tid];
            reinterpret_cast<uint4*>(k_cache + static_cast<size_t>(dst_phys) * 256u)[tid] = kv;
        } else if (tid < 32u) {
            uint32_t j = tid - 16u;
            uint4 vv = reinterpret_cast<const uint4*>(v_cache + static_cast<size_t>(src_phys) * 256u)[j];
            reinterpret_cast<uint4*>(v_cache + static_cast<size_t>(dst_phys) * 256u)[j] = vv;
        } else if (tid < 40u && ik_cache != nullptr) {
            uint32_t j = tid - 32u;
            uint4 iv = reinterpret_cast<const uint4*>(ik_cache + static_cast<size_t>(src_phys) * 128u)[j];
            reinterpret_cast<uint4*>(ik_cache + static_cast<size_t>(dst_phys) * 128u)[j] = iv;
        } else if (tid == 40u) {
            k_scales[dst_phys] = k_scales[src_phys];
        } else if (tid == 41u) {
            v_scales[dst_phys] = v_scales[src_phys];
        } else if (tid == 42u && ik_scales != nullptr) {
            ik_scales[dst_phys] = ik_scales[src_phys];
        }
        __syncthreads();
    }
}

// 4b. Compact accepted Branch B native BF16 KV (+ optional FP16 indexer K) entries down to `[pos0 + 1 .. +n_copy)`.
// Grid: (1, 1, 1), Block: 128. Sequential forward copy with `__syncthreads()` is overlap-safe for any `branch_split >= 2`.
extern "C" __global__ void smalltide_nemochonk_dsa_kv_compact_bf16_f32(
    uint16_t* k_cache,
    uint16_t* v_cache,
    uint16_t* ik_cache,
    const uint32_t* __restrict__ page_table,
    uint32_t pos0,
    uint32_t branch_split,
    uint32_t n_copy
) {
    uint32_t tid = threadIdx.x;
    if (tid >= 128u || n_copy == 0u || branch_split <= 1u) return;
    st_pdl_wait();

    for (uint32_t i = 0u; i < n_copy; ++i) {
        uint32_t src_phys = nc_kv_phys(page_table, pos0 + branch_split + i);
        uint32_t dst_phys = nc_kv_phys(page_table, pos0 + 1u + i);
        if (tid < 32u) {
            uint4 kv = reinterpret_cast<const uint4*>(k_cache + static_cast<size_t>(src_phys) * 256u)[tid];
            reinterpret_cast<uint4*>(k_cache + static_cast<size_t>(dst_phys) * 256u)[tid] = kv;
        } else if (tid < 64u) {
            uint32_t j = tid - 32u;
            uint4 vv = reinterpret_cast<const uint4*>(v_cache + static_cast<size_t>(src_phys) * 256u)[j];
            reinterpret_cast<uint4*>(v_cache + static_cast<size_t>(dst_phys) * 256u)[j] = vv;
        } else if (tid < 80u && ik_cache != nullptr) {
            uint32_t j = tid - 64u;
            uint4 iv = reinterpret_cast<const uint4*>(ik_cache + static_cast<size_t>(src_phys) * 128u)[j];
            reinterpret_cast<uint4*>(ik_cache + static_cast<size_t>(dst_phys) * 128u)[j] = iv;
        }
        __syncthreads();
    }
}

// 5. Fast 1-CTA GPU Top-2 argmax writing `[top1_id: u32, top2_id: u32]` with ZERO host sync.
// Deterministic lower-index tie-breaking. Grid: (1, 1, 1), Block: 256.
struct NcTop2Pair {
    float v1;
    uint32_t i1;
    float v2;
    uint32_t i2;
};

__device__ __forceinline__ bool nc_top2_better(float av, uint32_t ai, float bv, uint32_t bi) {
    return (av > bv) || (av == bv && ai < bi);
}

__device__ __forceinline__ void nc_top2_push(NcTop2Pair& t, float v, uint32_t i) {
    if (i == 0xFFFFFFFFu) return;
    if (nc_top2_better(v, i, t.v1, t.i1)) {
        t.v2 = t.v1;
        t.i2 = t.i1;
        t.v1 = v;
        t.i1 = i;
    } else if (i != t.i1 && nc_top2_better(v, i, t.v2, t.i2)) {
        t.v2 = v;
        t.i2 = i;
    }
}

extern "C" __global__ void smalltide_top2_row_f32(
    uint32_t* __restrict__ out_ids,
    const float* __restrict__ logits,
    uint32_t vocab
) {
    st_pdl_wait();
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;

    NcTop2Pair t;
    t.v1 = -INFINITY;
    t.i1 = 0xFFFFFFFFu;
    t.v2 = -INFINITY;
    t.i2 = 0xFFFFFFFFu;

    uint32_t n4 = vocab >> 2;
    bool aligned16 = (reinterpret_cast<uintptr_t>(logits) & 15u) == 0u;
    if (aligned16) {
        const float4* l4 = reinterpret_cast<const float4*>(logits);
        for (uint32_t i = tid; i < n4; i += 256u) {
            float4 v = __ldg(l4 + i);
            uint32_t base = i << 2;
            nc_top2_push(t, v.x, base + 0u);
            nc_top2_push(t, v.y, base + 1u);
            nc_top2_push(t, v.z, base + 2u);
            nc_top2_push(t, v.w, base + 3u);
        }
        uint32_t tail_base = n4 << 2;
        for (uint32_t idx = tail_base + tid; idx < vocab; idx += 256u) {
            nc_top2_push(t, __ldg(logits + idx), idx);
        }
    } else {
        for (uint32_t idx = tid; idx < vocab; idx += 256u) {
            nc_top2_push(t, __ldg(logits + idx), idx);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov1 = __shfl_down_sync(0xFFFFFFFFu, t.v1, off);
        uint32_t oi1 = __shfl_down_sync(0xFFFFFFFFu, t.i1, off);
        float ov2 = __shfl_down_sync(0xFFFFFFFFu, t.v2, off);
        uint32_t oi2 = __shfl_down_sync(0xFFFFFFFFu, t.i2, off);
        nc_top2_push(t, ov1, oi1);
        nc_top2_push(t, ov2, oi2);
    }

    __shared__ float s_v1[8];
    __shared__ uint32_t s_i1[8];
    __shared__ float s_v2[8];
    __shared__ uint32_t s_i2[8];
    if (lane == 0u) {
        s_v1[wid] = t.v1;
        s_i1[wid] = t.i1;
        s_v2[wid] = t.v2;
        s_i2[wid] = t.i2;
    }
    __syncthreads();

    if (tid == 0u) {
        NcTop2Pair best = t;
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) {
            nc_top2_push(best, s_v1[w], s_i1[w]);
            nc_top2_push(best, s_v2[w], s_i2[w]);
        }
        out_ids[0] = (best.i1 == 0xFFFFFFFFu) ? 0u : best.i1;
        out_ids[1] = (best.i2 == 0xFFFFFFFFu) ? 0u : best.i2;
    }
}
