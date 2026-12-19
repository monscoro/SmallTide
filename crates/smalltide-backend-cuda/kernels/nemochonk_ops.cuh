// SmallTide CUDA (sm_80..sm_121) Mistral 5 Nano / Flash (NemoChonk) Kernels.
// All kernels use Warp/Wave32 reductions and keep 1:1 parity with `nemochonk_ops.hip`.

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

__device__ __forceinline__ float nc_block256_sum(float v, float* s_warp) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    v = wave32_sum(v);
    if (lane == 0u) s_warp[wid] = v;
    __syncthreads();
    if (wid == 0u) {
        float w = (lane < (blockDim.x >> 5)) ? s_warp[lane] : 0.0f;
        w = wave32_sum(w);
        if (lane == 0u) s_warp[0] = w;
    }
    __syncthreads();
    return s_warp[0];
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
        if (wid < 2u) {
            float v = (lane < 8u) ? s_red[wid][lane] : 0.0f;
            float tot = wave32_sum(v);
            if (lane == 0u) s_inv[wid] = rsqrtf(tot / static_cast<float>(hidden) + eps);
        }
        __syncthreads();

        float ia = s_inv[0];
        float ib = s_inv[1];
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

// Grid: (num_heads, 4, 1), Block: 128 (4 warps/block, 4 v-rows/warp -> 16 v-rows/block).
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
    uint32_t v0 = blockIdx.y * 16u + wid * 4u;
    if (h >= num_heads || v0 + 3u >= 64u) return;

    const float4* sin4 = reinterpret_cast<const float4*>(state_in);
    size_t head_v0 = static_cast<size_t>(h) * 64u + v0;
    float4 s0 = sin4[(head_v0 + 0u) * 32u + lane];
    float4 s1 = sin4[(head_v0 + 1u) * 32u + lane];
    float4 s2 = sin4[(head_v0 + 2u) * 32u + lane];
    float4 s3 = sin4[(head_v0 + 3u) * 32u + lane];

    float a_log_exp = expf(a_log[h]);
    float dt_b = dt_bias[h];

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
    sout4[(head_v0 + 0u) * 32u + lane] = s0;
    sout4[(head_v0 + 1u) * 32u + lane] = s1;
    sout4[(head_v0 + 2u) * 32u + lane] = s2;
    sout4[(head_v0 + 3u) * 32u + lane] = s3;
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
        float m[8];
        float sq = 0.0f;
        uint32_t k = 0u;
        for (uint32_t j = lane; j < head_dim; j += 32u, ++k) {
            float mj = op[j] * nc_silu(zp[j]);
            m[k] = mj;
            sq = fmaf(mj, mj, sq);
        }
        float tot = wave32_sum(sq);
        float inv = rsqrtf(tot / static_cast<float>(head_dim) + eps);
        k = 0u;
        for (uint32_t j = lane; j < head_dim; j += 32u, ++k) {
            dp[j] = m[k] * inv * wp[j];
        }
        return;
    }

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

// Grid: (rows, 1, 1), Block: 256.
// Exact 4-pass 256-bucket MSB radix top-K selection over negative/positive scores + exact tie fill.
extern "C" __global__ void smalltide_nemochonk_dsa_indexer_topk_f32(
    uint32_t* __restrict__ topk_indices_out,
    const float* __restrict__ scores_scratch,
    uint32_t pos0,
    uint32_t rows,
    uint32_t score_stride,
    uint32_t topk
) {
    uint32_t r = blockIdx.x;
    if (r >= rows || topk == 0u) return;
    uint32_t pos = pos0 + r;
    uint32_t n_valid = pos + 1u;
    if (n_valid <= topk) return;

    uint32_t tid = threadIdx.x;
    const float* sc = scores_scratch + static_cast<size_t>(r) * score_stride;
    uint32_t* dst = topk_indices_out + static_cast<size_t>(r) * topk;

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_pmask;
    __shared__ uint32_t s_krem;
    __shared__ uint32_t s_write;

    if (tid == 0u) {
        s_prefix = 0u;
        s_pmask = 0u;
        s_krem = topk;
        s_write = 0u;
    }
    __syncthreads();

    for (uint32_t pass = 0u; pass < 4u; ++pass) {
        uint32_t shift = 24u - pass * 8u;
        uint32_t prefix = s_prefix;
        uint32_t pmask = s_pmask;
        s_hist[tid] = 0u;
        __syncthreads();

        for (uint32_t s = tid; s < n_valid; s += 256u) {
            uint32_t key = nc_float_to_asc_u32(sc[s]);
            if ((key & pmask) == prefix) {
                atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0u) {
            uint32_t krem = s_krem;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                uint32_t c = s_hist[b];
                if (c >= krem) {
                    chosen = static_cast<uint32_t>(b);
                    break;
                }
                krem -= c;
            }
            s_prefix = prefix | (chosen << shift);
            s_pmask = pmask | (0xFFu << shift);
            s_krem = krem;
        }
        __syncthreads();
    }

    uint32_t thresh_key = s_prefix;

    // Pass 1: strictly > thresh_key
    for (uint32_t s = tid; s < n_valid; s += 256u) {
        if (nc_float_to_asc_u32(sc[s]) > thresh_key) {
            uint32_t idx = atomicAdd(&s_write, 1u);
            if (idx < topk) dst[idx] = s;
        }
    }
    __syncthreads();

    // Pass 2: tie fill == thresh_key
    if (s_write < topk) {
        for (uint32_t s = tid; s < n_valid; s += 256u) {
            if (nc_float_to_asc_u32(sc[s]) == thresh_key) {
                uint32_t idx = atomicAdd(&s_write, 1u);
                if (idx < topk) {
                    dst[idx] = s;
                } else {
                    break;
                }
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

        // Online softmax across 32 keys for heads 0..15
        if (tid < 16u) {
            float sc_row[32];
            float tile_max = -3.4028234e38f;
            #pragma unroll
            for (uint32_t j = 0u; j < 32u; ++j) {
                if (s_phys[j] != 0xFFFFFFFFu) {
                    float raw = s_part[0][tid][j] + s_part[1][tid][j] + s_part[2][tid][j] + s_part[3][tid][j];
                    float s = raw * s_ksc[j] * 0.0625f;
                    sc_row[j] = s;
                    if (s > tile_max) tile_max = s;
                } else {
                    sc_row[j] = -3.4028234e38f;
                }
            }
            float old_max = s_rmax[tid];
            float new_max = fmaxf(old_max, tile_max);
            float alpha = (old_max > -1e37f) ? expf(old_max - new_max) : 0.0f;
            float rsum = 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < 32u; ++j) {
                float p = (sc_row[j] > -1e37f) ? expf(sc_row[j] - new_max) : 0.0f;
                rsum += p;
                s_p[tid][j] = __half_as_ushort(__float2half_rn(p));
            }
            s_rmax[tid] = new_max;
            s_rsum[tid] = fmaf(s_rsum[tid], alpha, rsum);
            s_alpha[tid] = alpha;
        }
        __syncthreads();

        // Decode 32 V tokens (scaled by v_scale) into s_kv
        {
            uint32_t phys = s_phys[kv_row];
            uint2* dst2 = reinterpret_cast<uint2*>(&s_kv[kv_row][kv_col0]);
            if (phys == 0xFFFFFFFFu) {
                uint2 z = make_uint2(0u, 0u);
                #pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) dst2[i] = z;
            } else {
                float vsc = s_vsc[kv_row];
                const uint4* src4 = reinterpret_cast<const uint4*>(v_cache + static_cast<size_t>(phys) * 256u + kv_col0);
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    uint4 w = __ldg(src4 + i);
                    uint32_t ww[4] = {w.x, w.y, w.z, w.w};
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        float4 d = decode_fp8x4(ww[j]);
                        dst2[i * 4u + j] = make_uint2(
                            pack_f16x2_rn(fminf(fmaxf(d.x * vsc, -65504.0f), 65504.0f), fminf(fmaxf(d.y * vsc, -65504.0f), 65504.0f)),
                            pack_f16x2_rn(fminf(fmaxf(d.z * vsc, -65504.0f), 65504.0f), fminf(fmaxf(d.w * vsc, -65504.0f), 65504.0f))
                        );
                    }
                }
            }
        }
        __syncthreads();

        // Rescale O and compute P @ V over 2 K-tiles (keys 0..15, 16..31)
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
                uint32_t col_lo = d_base + (nt << 4) + g;
                uint32_t col_hi = col_lo + 8u;
                uint32_t b0_lo = static_cast<uint32_t>(s_kv[kp + k_off_lo][col_lo])
                               | (static_cast<uint32_t>(s_kv[kp + k_off_lo + 1u][col_lo]) << 16);
                uint32_t b1_lo = static_cast<uint32_t>(s_kv[kp + k_off_hi][col_lo])
                               | (static_cast<uint32_t>(s_kv[kp + k_off_hi + 1u][col_lo]) << 16);
                uint32_t b0_hi = static_cast<uint32_t>(s_kv[kp + k_off_lo][col_hi])
                               | (static_cast<uint32_t>(s_kv[kp + k_off_lo + 1u][col_hi]) << 16);
                uint32_t b1_hi = static_cast<uint32_t>(s_kv[kp + k_off_hi][col_hi])
                               | (static_cast<uint32_t>(s_kv[kp + k_off_hi + 1u][col_hi]) << 16);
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
    uint32_t n_launch_work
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

    uint32_t slot = slot_table[tid];
    s_slot[tid] = slot;
    uint32_t c = (slot != 0xFFFFFFFFu) ? s_cnt[tid] : 0u;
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

    if (tid == 0u) {
        uint32_t wt = 0u, ot = 0u;
        for (uint32_t w = 0u; w < 16u; ++w) {
            uint32_t wn = s_wsum[w], on = s_osum[w];
            s_wsum[w] = wt;
            s_osum[w] = ot;
            wt += wn;
            ot += on;
        }
        s_tot_nw = wt;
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
    uint32_t top_k
) {
    uint32_t wi = SplitW2 ? blockIdx.x / 4u : blockIdx.x;
    uint32_t slot = work[wi * 4u + 0u];
    uint32_t p0 = work[wi * 4u + 1u];
    uint32_t np = work[wi * 4u + 2u];
    if (np == 0u) return;

    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;

    __shared__ uint32_t s_pairs[16];
    if (tid < np && tid < 16u) s_pairs[tid] = pairs[p0 + tid];
    __syncthreads();

    if (wid >= 4u) return;
    uint32_t n0 = (blockIdx.y * 4u + wid) * 16u;
    if (n0 >= N) return;

    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint8_t* w_base = slab + (IS_W1 ? hdr->w13_weight_offset : hdr->w2_weight_offset);
    const uint8_t* s_base = slab + (IS_W1 ? hdr->w13_scale_offset : hdr->w2_scale_offset);
    size_t wrow = K >> 1;
    size_t srow = K >> 5;

    if (np == 1u) {
        uint32_t q0 = s_pairs[0];
        uint32_t x_row = IS_W1 ? (q0 / top_k) : q0;
        const uint4* xv = reinterpret_cast<const uint4*>(x16 + static_cast<size_t>(x_row) * K);

        uint32_t row_sub = lane >> 1;
        uint32_t sub = lane & 1u;
        uint32_t out_row = n0 + row_sub;
        float acc = 0.0f;
        if (out_row < N) {
            const uint4* wv = reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(out_row) * wrow);
            const uint8_t* sv = s_base + static_cast<size_t>(out_row) * srow;
            uint32_t n_blk = K >> 5;
            for (uint32_t b = sub; b < n_blk; b += 2u) {
                uint4 w16 = __ldg(wv + b);
                float bs = decode_ue8m0(sv[b]);

                uint32_t xoff = b << 2;
                uint4 xa = __ldg(xv + xoff + 0u);
                uint4 xb = __ldg(xv + xoff + 1u);
                uint4 xc = __ldg(xv + xoff + 2u);
                uint4 xd = __ldg(xv + xoff + 3u);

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
            }
        }
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
        if (sub == 0u && out_row < N) {
            if constexpr (IS_W1) {
                __half* dst = reinterpret_cast<__half*>(out_ptr);
                dst[static_cast<size_t>(q0) * N + out_row] = __float2half_rn(nc_clamped_relu2(acc, 16.0f));
            } else {
                float* dst = reinterpret_cast<float*>(out_ptr);
                dst[static_cast<size_t>(q0) * N + out_row] = acc;
            }
        }
        return;
    }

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
    for (uint32_t b = 0u; b < n_blk; ++b) {
        uint32_t k = b << 5;
        uint32_t woff = (k >> 1) + t4 * 4u;
        uint32_t wl = blo ? __ldg(reinterpret_cast<const uint32_t*>(w_lo + woff)) : 0u;
        uint32_t wh = bhi ? __ldg(reinterpret_cast<const uint32_t*>(w_hi + woff)) : 0u;
        float sl = blo ? decode_ue8m0(s_lo[b]) : 0.0f;
        float sh = bhi ? decode_ue8m0(s_hi[b]) : 0.0f;

        uint32_t al[4], ah[4];
        nc_e2m1x8_to_f16x2_unscaled(wl, al[0], al[1], al[2], al[3]);
        nc_e2m1x8_to_f16x2_unscaled(wh, ah[0], ah[1], ah[2], ah[3]);

        uint32_t xoff = k + t4 * 8u;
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
    }

    uint32_t m0 = t4 * 2u, m1 = m0 + 1u, m2 = 8u + m0, m3 = m2 + 1u;
    auto write_elem = [&](uint32_t m_idx, uint32_t out_n, float val) {
        size_t dst_idx = static_cast<size_t>(s_pairs[m_idx]) * N + out_n;
        if constexpr (IS_W1) {
            reinterpret_cast<__half*>(out_ptr)[dst_idx] = __float2half_rn(nc_clamped_relu2(val, 16.0f));
        } else {
            reinterpret_cast<float*>(out_ptr)[dst_idx] = val;
        }
    };
    if (blo) {
        if (m0 < np) write_elem(m0, nl, c.v[0]);
        if (m1 < np) write_elem(m1, nl, c.v[1]);
        if (!skip_hi) {
            if (m2 < np) write_elem(m2, nl, c.v[4]);
            if (m3 < np) write_elem(m3, nl, c.v[5]);
        }
    }
    if (bhi) {
        if (m0 < np) write_elem(m0, nh, c.v[2]);
        if (m1 < np) write_elem(m1, nh, c.v[3]);
        if (!skip_hi) {
            if (m2 < np) write_elem(m2, nh, c.v[6]);
            if (m3 < np) write_elem(m3, nh, c.v[7]);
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
    uint32_t top_k
) {
    nc_moe_mxfp4_body<true>(mid16, x16, pool, work, pairs, slab_stride, hidden, inter, top_k);
}

// Zero-atomic Sparse Neuron-Major W2 engine (`hdr->_reserved[0] == 1`):
// - Grid: `(n_launch_work, ceil(hidden / 64), 1)` (120 active CTAs at `rows = 1`, up to 480 CTAs at `rows = 4`),
//   Block: 256 (`8` warps, `N_TILE = 64` outputs per CTA, 2 warps/scheduler even at 1 CTA/SM!).
// - Single-pass `256 x 16 = 4096`-neuron compaction uses a 16-bit `mask16` (only two `uint4` loads/thread)
//   and 2 `__syncthreads()`, with zero local-memory arrays (`8.03 KiB` shared memory total).
// - Inside each of the 8 warps (`wid in 0..8`), the 4 8-lane sub-warps (`sub = lane >> 3`, `col_tid = lane & 7`)
//   walk 4 ADJACENT active neurons (`idx + 0..3`, `idx += 4`) so `g = k >> 5` stays coherent across the
//   entire warp and each 8-lane sub-warp loads 1 exact 32-byte coalesced sector per active neuron!
__device__ __forceinline__ void nc_moe_w2_neuron_major_sparse(
    float* __restrict__ tmp,
    const __half* __restrict__ mid16,
    const uint8_t* __restrict__ slab,
    const ExpertSlabHeaderGpu* __restrict__ hdr,
    const uint32_t* __restrict__ exp_pairs,
    uint32_t np,
    uint32_t hidden,
    uint32_t inter
) {
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;

    __shared__ uint32_t s_warp_cnt[8];
    __shared__ union {
        uint16_t nz_k[4096];
        float4 red4[4][8][16];
    } smem;

    const uint8_t* w2_base = slab + hdr->w2_weight_offset;
    const uint8_t* s2_base = slab + hdr->w2_scale_offset;
    size_t w2_k_stride = static_cast<size_t>(hidden >> 1);
    size_t s2_g_stride = static_cast<size_t>(hidden);

    uint32_t col_tid = lane & 7u;
    uint32_t sub = lane >> 3;
    uint32_t tile_col0 = blockIdx.y * 64u;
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
            if (k_rel < chunk_len) {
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

            uint32_t per_warp = ((nnz + 31u) >> 5) << 2;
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
                    uint32_t idx = w_beg;
                    for (; idx + 7u < w_end; idx += 8u) {
                        uint32_t ka = k_chunk + static_cast<uint32_t>(smem.nz_k[idx + sub]);
                        uint32_t kb = k_chunk + static_cast<uint32_t>(smem.nz_k[idx + 4u + sub]);
                        uint32_t wa = __ldg(reinterpret_cast<const uint32_t*>(w2_base + static_cast<size_t>(ka) * w2_k_stride + w2_col_off));
                        uint32_t wb = __ldg(reinterpret_cast<const uint32_t*>(w2_base + static_cast<size_t>(kb) * w2_k_stride + w2_col_off));
                        float ma = __half2float(__ldg(mid0 + ka));
                        float mb = __half2float(__ldg(mid0 + kb));

                        uint32_t ga = ka >> 5;
                        if (ga != cur_g) {
                            cur_g = ga;
                            decode_sc8(__ldg(reinterpret_cast<const uint2*>(s2_base + static_cast<size_t>(ga) * s2_g_stride + s2_col_off)));
                        }
                        {
                            float4 ev, od;
                            e2m1x8(wa, ev, od);
                            acc0[0] = fmaf(ma, ev.x * sc[0], acc0[0]); acc0[1] = fmaf(ma, od.x * sc[1], acc0[1]);
                            acc0[2] = fmaf(ma, ev.y * sc[2], acc0[2]); acc0[3] = fmaf(ma, od.y * sc[3], acc0[3]);
                            acc0[4] = fmaf(ma, ev.z * sc[4], acc0[4]); acc0[5] = fmaf(ma, od.z * sc[5], acc0[5]);
                            acc0[6] = fmaf(ma, ev.w * sc[6], acc0[6]); acc0[7] = fmaf(ma, od.w * sc[7], acc0[7]);
                        }
                        uint32_t gb = kb >> 5;
                        if (gb != cur_g) {
                            cur_g = gb;
                            decode_sc8(__ldg(reinterpret_cast<const uint2*>(s2_base + static_cast<size_t>(gb) * s2_g_stride + s2_col_off)));
                        }
                        {
                            float4 ev, od;
                            e2m1x8(wb, ev, od);
                            acc0[0] = fmaf(mb, ev.x * sc[0], acc0[0]); acc0[1] = fmaf(mb, od.x * sc[1], acc0[1]);
                            acc0[2] = fmaf(mb, ev.y * sc[2], acc0[2]); acc0[3] = fmaf(mb, od.y * sc[3], acc0[3]);
                            acc0[4] = fmaf(mb, ev.z * sc[4], acc0[4]); acc0[5] = fmaf(mb, od.z * sc[5], acc0[5]);
                            acc0[6] = fmaf(mb, ev.w * sc[6], acc0[6]); acc0[7] = fmaf(mb, od.w * sc[7], acc0[7]);
                        }
                    }
                    for (; idx < w_end; idx += 4u) {
                        uint32_t my_i = idx + sub;
                        if (my_i < w_end) {
                            uint32_t k = k_chunk + static_cast<uint32_t>(smem.nz_k[my_i]);
                            uint32_t w8 = __ldg(reinterpret_cast<const uint32_t*>(w2_base + static_cast<size_t>(k) * w2_k_stride + w2_col_off));
                            float m0 = __half2float(__ldg(mid0 + k));
                            uint32_t g = k >> 5;
                            if (g != cur_g) {
                                cur_g = g;
                                decode_sc8(__ldg(reinterpret_cast<const uint2*>(s2_base + static_cast<size_t>(g) * s2_g_stride + s2_col_off)));
                            }
                            float4 ev, od;
                            e2m1x8(w8, ev, od);
                            acc0[0] = fmaf(m0, ev.x * sc[0], acc0[0]); acc0[1] = fmaf(m0, od.x * sc[1], acc0[1]);
                            acc0[2] = fmaf(m0, ev.y * sc[2], acc0[2]); acc0[3] = fmaf(m0, od.y * sc[3], acc0[3]);
                            acc0[4] = fmaf(m0, ev.z * sc[4], acc0[4]); acc0[5] = fmaf(m0, od.z * sc[5], acc0[5]);
                            acc0[6] = fmaf(m0, ev.w * sc[6], acc0[6]); acc0[7] = fmaf(m0, od.w * sc[7], acc0[7]);
                        }
                    }
                } else {
                    for (uint32_t idx = w_beg; idx < w_end; idx += 4u) {
                        uint32_t my_i = idx + sub;
                        if (my_i < w_end) {
                            uint32_t k = k_chunk + static_cast<uint32_t>(smem.nz_k[my_i]);
                            uint32_t w8 = __ldg(reinterpret_cast<const uint32_t*>(w2_base + static_cast<size_t>(k) * w2_k_stride + w2_col_off));
                            float m0 = __half2float(__ldg(mid0 + k));
                            float m1 = __half2float(__ldg(mid1 + k));
                            float m2 = (r_cnt > 2u) ? __half2float(__ldg(mid2 + k)) : 0.0f;
                            float m3 = (r_cnt > 3u) ? __half2float(__ldg(mid3 + k)) : 0.0f;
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
                        }
                    }
                }
            }
            if (k_chunk + 4096u < inter) __syncthreads();
        }

        uint32_t r = tid >> 4;
        uint32_t f4_i = tid & 15u;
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
            acc0[j] += __shfl_xor_sync(0xFFFFFFFFu, acc0[j], 8);
            acc0[j] += __shfl_xor_sync(0xFFFFFFFFu, acc0[j], 16);
            if (r_cnt > 1u) {
                acc1[j] += __shfl_xor_sync(0xFFFFFFFFu, acc1[j], 8);
                acc1[j] += __shfl_xor_sync(0xFFFFFFFFu, acc1[j], 16);
            }
            if (r_cnt > 2u) {
                acc2[j] += __shfl_xor_sync(0xFFFFFFFFu, acc2[j], 8);
                acc2[j] += __shfl_xor_sync(0xFFFFFFFFu, acc2[j], 16);
            }
            if (r_cnt > 3u) {
                acc3[j] += __shfl_xor_sync(0xFFFFFFFFu, acc3[j], 8);
                acc3[j] += __shfl_xor_sync(0xFFFFFFFFu, acc3[j], 16);
            }
        }
        __syncthreads();

        if (lane < 8u) {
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
    uint32_t top_k
) {
    uint32_t wi = blockIdx.x;
    uint32_t np = work[wi * 4u + 2u];
    if (np == 0u) return;
    uint32_t slot = work[wi * 4u + 0u];
    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    if (hdr->_reserved[0] == 1u) {
        uint32_t p0 = work[wi * 4u + 1u];
        nc_moe_w2_neuron_major_sparse(tmp, mid16, slab, hdr, pairs + p0, np, hidden, inter);
        return;
    }
    nc_moe_mxfp4_body<false>(tmp, mid16, pool, work, pairs, slab_stride, inter, hidden, top_k);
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
        nc_moe_w2_neuron_major_sparse(tmp, mid16, slab, hdr, pairs + p0 + first, min(4u, np - first), hidden, inter);
        return;
    }
    if (first != 0u) return; // Row-major slabs use all pairs in one MMA tile.
    nc_moe_mxfp4_body<false, true>(tmp, mid16, pool, work, pairs, slab_stride, inter, hidden, top_k);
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

    if (tid == 0u) {
        const uint32_t* ids = route + static_cast<size_t>(r) * (2u * top_k);
        const float* wts = reinterpret_cast<const float*>(ids + top_k);
        if (renorm_slot_table != nullptr) {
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
        } else {
            for (uint32_t k = 0u; k < top_k; ++k) {
                s_ew[k] = wts[k];
            }
        }
    }
    __syncthreads();

    const float* tmp_r = tmp + static_cast<size_t>(r) * top_k * hidden;
    float* out_r = out + static_cast<size_t>(r) * hidden;

    bool aligned4 = ((hidden & 3u) == 0u)
        && ((reinterpret_cast<uintptr_t>(tmp) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(norm_w) & 15u) == 0u);

    if (aligned4 && hidden <= 1024u) {
        uint32_t h4 = hidden >> 2;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (tid < h4) {
            const float4* t4 = reinterpret_cast<const float4*>(tmp_r);
            for (uint32_t k = 0u; k < top_k; ++k) {
                float wk = s_ew[k];
                if (wk != 0.0f) {
                    float4 v = __ldg(t4 + static_cast<size_t>(k) * h4 + tid);
                    acc.x = fmaf(wk, v.x, acc.x);
                    acc.y = fmaf(wk, v.y, acc.y);
                    acc.z = fmaf(wk, v.z, acc.z);
                    acc.w = fmaf(wk, v.w, acc.w);
                }
            }
        }
        float sq = fmaf(acc.x, acc.x, fmaf(acc.y, acc.y, fmaf(acc.z, acc.z, acc.w * acc.w)));
        float inv = rsqrtf(nc_block256_sum(sq, s_w) / static_cast<float>(hidden) + eps);
        if (tid < h4) {
            float4 wv = __ldg(reinterpret_cast<const float4*>(norm_w) + tid);
            reinterpret_cast<float4*>(out_r)[tid] = make_float4(
                acc.x * inv * wv.x, acc.y * inv * wv.y, acc.z * inv * wv.z, acc.w * inv * wv.w
            );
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
