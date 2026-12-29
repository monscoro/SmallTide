// SmallTide RDNA 4 (gfx1200 / gfx1201) HIP Mistral 5 Nano / Flash (NemoChonk) Kernels.
// 1:1 Wave32 parity with `crates/smalltide-backend-cuda/kernels/nemochonk_ops.cuh`.

#define NC_KV_PAGE_POS 64u
#define NC_DOORBELL_LAYER_STRIDE 267328ull

__device__ __forceinline__ float nc_wave32_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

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

__device__ __forceinline__ uint32_t nc_float_to_asc_u32(float f) {
    uint32_t b = __float_as_uint(f);
    if ((b & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
    if (f == 0.0f) return 0x80000000u;
    uint32_t mask = (b & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return b ^ mask;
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

typedef _Float16 nc_half4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float nc_gdp_dot(float4 a, float4 b) {
    return wave32_sum(fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w))));
}

__device__ __forceinline__ st_half8 nc_e2m1x8_half8(uint32_t w) {
    float4 ev, od;
    e2m1x8(w, ev, od);
    st_half8 b;
    b[0] = (_Float16)ev.x; b[1] = (_Float16)od.x;
    b[2] = (_Float16)ev.y; b[3] = (_Float16)od.y;
    b[4] = (_Float16)ev.z; b[5] = (_Float16)od.z;
    b[6] = (_Float16)ev.w; b[7] = (_Float16)od.w;
    return b;
}

// ---------------------------------------------------------------------------
// 1. 3-Stream Wide Residual
// ---------------------------------------------------------------------------

// Grid: (rows, 1, 1), Block: 256.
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
                float4 x0 = p0[i], x1 = p1[i], x2 = p2[i];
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
                float4 x0 = p0[i], x1 = p1[i], x2 = p2[i];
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
                float4 w4 = pw[i];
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
                float4 x0 = p0[i], x1 = p1[i], x2 = p2[i];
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
                float4 w4a = pwa[i];
                float4 w4b = pwb[i];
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
        float4 uv = reinterpret_cast<const float4*>(u1)[tid];
        if (u2 != nullptr) {
            float4 uv2 = reinterpret_cast<const float4*>(u2)[tid];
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

        float4 vreg[3];
        float sq = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 3u; ++k) {
            uint32_t i = tid + k * 256u;
            if (i < h4) {
                float4 uv = pu1[i];
                if (pu2 != nullptr) {
                    float4 uv2 = pu2[i];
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
                float4 w4 = pw[i];
                float4 m = vreg[k];
                po[i] = make_float4(m.x * inv * w4.x, m.y * inv * w4.y, m.z * inv * w4.z, m.w * inv * w4.w);
            }
        }
        return;
    }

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
                float4 uv = pu1[i];
                if (pu2 != nullptr) {
                    float4 uv2 = pu2[i];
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
                float4 w4a = pwa[i];
                float4 w4b = pwb[i];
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
// 1b. 3-Stream Wide Residual with BF16 `streams` (Phase 1.1: HIP parity with the
//     CUDA `*_bf16s` kernels). `streams` are uint16 BF16 packed [rows, 3, hidden];
//     all arithmetic stays FP32 in registers, values are rounded (RNE) only on store,
//     and the mixed `m` for the read/norm epilogue comes from the pre-rounding
//     registers — identical semantics to `nemochonk_ops.cuh` (NcStreamTraits<true>).
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t nc_pack_bf16x2_rne(float a, float b) {
    return static_cast<uint32_t>(static_cast<uint16_t>(f32_to_bf16_rne(a)))
        | (static_cast<uint32_t>(static_cast<uint16_t>(f32_to_bf16_rne(b))) << 16);
}

__device__ __forceinline__ float nc_bf16_load1(const uint16_t* p, uint32_t i) {
    return __uint_as_float(static_cast<uint32_t>(p[i]) << 16);
}

__device__ __forceinline__ void nc_bf16_store1(uint16_t* p, uint32_t i, float v) {
    p[i] = static_cast<uint16_t>(f32_to_bf16_rne(v));
}

// Grid: ((hidden/4 + 255)/256, rows, 1), Block: 256. `emb` is FP32 [rows, hidden].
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
    uint2 b = make_uint2(nc_pack_bf16x2_rne(v.x, v.y), nc_pack_bf16x2_rne(v.z, v.w));
    uint2* dst = reinterpret_cast<uint2*>(out_bf16 + static_cast<size_t>(r) * hc_count * hidden);
    for (uint32_t s = 0u; s < hc_count; ++s) {
        dst[static_cast<size_t>(s) * h4 + d4] = b;
    }
}

// Grid: (rows, 1, 1), Block: 256.
extern "C" __global__ void smalltide_nemochonk_wide_read_rmsnorm_bf16s(
    float* __restrict__ out,
    const uint16_t* __restrict__ streams,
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

    const uint16_t* s0 = streams + static_cast<size_t>(r) * 3u * hidden;
    const uint16_t* s1 = s0 + hidden;
    const uint16_t* s2 = s1 + hidden;
    float* dst = out + static_cast<size_t>(r) * hidden;

    bool aligned4 = ((hidden & 3u) == 0u)
        && ((reinterpret_cast<uintptr_t>(streams) & 7u) == 0u)
        && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u)
        && (norm_w == nullptr || (reinterpret_cast<uintptr_t>(norm_w) & 15u) == 0u);

    if (norm_w == nullptr) {
        if (aligned4) {
            uint32_t h4 = hidden >> 2;
            const uint2* p0 = reinterpret_cast<const uint2*>(s0);
            const uint2* p1 = reinterpret_cast<const uint2*>(s1);
            const uint2* p2 = reinterpret_cast<const uint2*>(s2);
            float4* po = reinterpret_cast<float4*>(dst);
            for (uint32_t i = tid; i < h4; i += blockDim.x) {
                float4 x0 = decode_bf16x4(p0[i]), x1 = decode_bf16x4(p1[i]), x2 = decode_bf16x4(p2[i]);
                po[i] = make_float4(
                    fmaf(a0, x0.x, fmaf(a1, x1.x, a2 * x2.x)),
                    fmaf(a0, x0.y, fmaf(a1, x1.y, a2 * x2.y)),
                    fmaf(a0, x0.z, fmaf(a1, x1.z, a2 * x2.z)),
                    fmaf(a0, x0.w, fmaf(a1, x1.w, a2 * x2.w))
                );
            }
        } else {
            for (uint32_t d = tid; d < hidden; d += blockDim.x) {
                dst[d] = fmaf(a0, nc_bf16_load1(s0, d), fmaf(a1, nc_bf16_load1(s1, d), a2 * nc_bf16_load1(s2, d)));
            }
        }
        return;
    }

    __shared__ float s_w[8];
    if (aligned4 && hidden <= 3072u) {
        uint32_t h4 = hidden >> 2;
        const uint2* p0 = reinterpret_cast<const uint2*>(s0);
        const uint2* p1 = reinterpret_cast<const uint2*>(s1);
        const uint2* p2 = reinterpret_cast<const uint2*>(s2);
        const float4* pw = reinterpret_cast<const float4*>(norm_w);
        float4* po = reinterpret_cast<float4*>(dst);

        float4 vreg[3];
        float sq = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 3u; ++k) {
            uint32_t i = tid + k * 256u;
            if (i < h4) {
                float4 x0 = decode_bf16x4(p0[i]), x1 = decode_bf16x4(p1[i]), x2 = decode_bf16x4(p2[i]);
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
                float4 w4 = pw[i];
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
        float v = fmaf(a0, nc_bf16_load1(s0, d), fmaf(a1, nc_bf16_load1(s1, d), a2 * nc_bf16_load1(s2, d)));
        sq = fmaf(v, v, sq);
    }
    float tot = nc_block256_sum(sq, s_w);
    float inv = rsqrtf(tot / static_cast<float>(hidden) + eps);
    for (uint32_t d = tid; d < hidden; d += blockDim.x) {
        float v = fmaf(a0, nc_bf16_load1(s0, d), fmaf(a1, nc_bf16_load1(s1, d), a2 * nc_bf16_load1(s2, d)));
        dst[d] = v * inv * norm_w[d];
    }
}

// Grid: (rows, 1, 1), Block: 256.
extern "C" __global__ void smalltide_nemochonk_wide_read_dual_rmsnorm_bf16s(
    float* __restrict__ out_a,
    float* __restrict__ out_b,
    const uint16_t* __restrict__ streams,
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

    const uint16_t* s0 = streams + static_cast<size_t>(r) * 3u * hidden;
    const uint16_t* s1 = s0 + hidden;
    const uint16_t* s2 = s1 + hidden;
    float* dst_a = out_a + static_cast<size_t>(r) * hidden;
    float* dst_b = out_b + static_cast<size_t>(r) * hidden;

    __shared__ float s_red[2][8];
    __shared__ float s_inv[2];

    bool aligned4 = ((hidden & 3u) == 0u)
        && ((reinterpret_cast<uintptr_t>(streams) & 7u) == 0u)
        && ((reinterpret_cast<uintptr_t>(out_a) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(out_b) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(norm_w_a) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(norm_w_b) & 15u) == 0u);

    if (aligned4 && hidden <= 3072u) {
        uint32_t h4 = hidden >> 2;
        const uint2* p0 = reinterpret_cast<const uint2*>(s0);
        const uint2* p1 = reinterpret_cast<const uint2*>(s1);
        const uint2* p2 = reinterpret_cast<const uint2*>(s2);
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
                float4 x0 = decode_bf16x4(p0[i]), x1 = decode_bf16x4(p1[i]), x2 = decode_bf16x4(p2[i]);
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
                float4 w4a = pwa[i];
                float4 w4b = pwb[i];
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
        float x0 = nc_bf16_load1(s0, d), x1 = nc_bf16_load1(s1, d), x2 = nc_bf16_load1(s2, d);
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
        float x0 = nc_bf16_load1(s0, d), x1 = nc_bf16_load1(s1, d), x2 = nc_bf16_load1(s2, d);
        float a = fmaf(aa0, x0, fmaf(aa1, x1, aa2 * x2));
        float b = fmaf(ab0, x0, fmaf(ab1, x1, ab2 * x2));
        dst_a[d] = a * ia * norm_w_a[d];
        dst_b[d] = b * ib * norm_w_b[d];
    }
}

// Grid: (rows, 1, 1), Block: 256.
extern "C" __global__ void smalltide_nemochonk_wide_write_read_rmsnorm_bf16s(
    float* __restrict__ out,
    uint16_t* __restrict__ streams,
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

    uint16_t* s0 = streams + static_cast<size_t>(r) * 3u * hidden;
    uint16_t* s1 = s0 + hidden;
    uint16_t* s2 = s1 + hidden;
    const float* u1 = update + static_cast<size_t>(r) * hidden;
    const float* u2 = (add_update2 != nullptr) ? (add_update2 + static_cast<size_t>(r) * hidden) : nullptr;
    float* dst = out + static_cast<size_t>(r) * hidden;
    __shared__ float s_warp[8];

    bool aligned4 = ((hidden & 3u) == 0u)
        && ((reinterpret_cast<uintptr_t>(streams) & 7u) == 0u)
        && ((reinterpret_cast<uintptr_t>(update) & 15u) == 0u)
        && (add_update2 == nullptr || (reinterpret_cast<uintptr_t>(add_update2) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u)
        && (norm_w == nullptr || (reinterpret_cast<uintptr_t>(norm_w) & 15u) == 0u);

    if (aligned4 && hidden <= 3072u) {
        uint32_t h4 = hidden >> 2;
        uint2* p0 = reinterpret_cast<uint2*>(s0);
        uint2* p1 = reinterpret_cast<uint2*>(s1);
        uint2* p2 = reinterpret_cast<uint2*>(s2);
        const float4* pu1 = reinterpret_cast<const float4*>(u1);
        const float4* pu2 = reinterpret_cast<const float4*>(u2);
        float4* po = reinterpret_cast<float4*>(dst);

        float4 vreg[3];
        float sq = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 3u; ++k) {
            uint32_t i = tid + k * 256u;
            if (i < h4) {
                float4 uv = pu1[i];
                if (pu2 != nullptr) {
                    float4 uv2 = pu2[i];
                    uv.x += uv2.x; uv.y += uv2.y; uv.z += uv2.z; uv.w += uv2.w;
                }
                float4 x0 = decode_bf16x4(p0[i]);
                float4 x1 = decode_bf16x4(p1[i]);
                float4 x2 = decode_bf16x4(p2[i]);
                float4 nx0 = make_float4(fmaf(g0, x0.x, w0 * uv.x), fmaf(g0, x0.y, w0 * uv.y), fmaf(g0, x0.z, w0 * uv.z), fmaf(g0, x0.w, w0 * uv.w));
                float4 nx1 = make_float4(fmaf(g1, x1.x, w1 * uv.x), fmaf(g1, x1.y, w1 * uv.y), fmaf(g1, x1.z, w1 * uv.z), fmaf(g1, x1.w, w1 * uv.w));
                float4 nx2 = make_float4(fmaf(g2, x2.x, w2 * uv.x), fmaf(g2, x2.y, w2 * uv.y), fmaf(g2, x2.z, w2 * uv.z), fmaf(g2, x2.w, w2 * uv.w));
                p0[i] = make_uint2(nc_pack_bf16x2_rne(nx0.x, nx0.y), nc_pack_bf16x2_rne(nx0.z, nx0.w));
                p1[i] = make_uint2(nc_pack_bf16x2_rne(nx1.x, nx1.y), nc_pack_bf16x2_rne(nx1.z, nx1.w));
                p2[i] = make_uint2(nc_pack_bf16x2_rne(nx2.x, nx2.y), nc_pack_bf16x2_rne(nx2.z, nx2.w));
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
                float4 w4 = pw[i];
                float4 m = vreg[k];
                po[i] = make_float4(m.x * inv * w4.x, m.y * inv * w4.y, m.z * inv * w4.z, m.w * inv * w4.w);
            }
        }
        return;
    }

    float sq = 0.0f;
    for (uint32_t d = tid; d < hidden; d += blockDim.x) {
        float u = u1[d] + ((u2 != nullptr) ? u2[d] : 0.0f);
        float nx0 = fmaf(g0, nc_bf16_load1(s0, d), w0 * u);
        float nx1 = fmaf(g1, nc_bf16_load1(s1, d), w1 * u);
        float nx2 = fmaf(g2, nc_bf16_load1(s2, d), w2 * u);
        nc_bf16_store1(s0, d, nx0); nc_bf16_store1(s1, d, nx1); nc_bf16_store1(s2, d, nx2);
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
        float m = fmaf(a0, nc_bf16_load1(s0, d), fmaf(a1, nc_bf16_load1(s1, d), a2 * nc_bf16_load1(s2, d)));
        dst[d] = m * inv * norm_w[d];
    }
}

// Grid: (rows, 1, 1), Block: 256.
extern "C" __global__ void smalltide_nemochonk_wide_write_read_dual_rmsnorm_bf16s(
    float* __restrict__ out_a,
    float* __restrict__ out_b,
    uint16_t* __restrict__ streams,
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

    uint16_t* s0 = streams + static_cast<size_t>(r) * 3u * hidden;
    uint16_t* s1 = s0 + hidden;
    uint16_t* s2 = s1 + hidden;
    const float* u1 = update + static_cast<size_t>(r) * hidden;
    const float* u2 = (add_update2 != nullptr) ? (add_update2 + static_cast<size_t>(r) * hidden) : nullptr;
    float* dst_a = out_a + static_cast<size_t>(r) * hidden;
    float* dst_b = out_b + static_cast<size_t>(r) * hidden;

    __shared__ float s_red[2][8];
    __shared__ float s_inv[2];

    bool aligned4 = ((hidden & 3u) == 0u)
        && ((reinterpret_cast<uintptr_t>(streams) & 7u) == 0u)
        && ((reinterpret_cast<uintptr_t>(update) & 15u) == 0u)
        && (add_update2 == nullptr || (reinterpret_cast<uintptr_t>(add_update2) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(out_a) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(out_b) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(norm_w_a) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(norm_w_b) & 15u) == 0u);

    if (aligned4 && hidden <= 3072u) {
        uint32_t h4 = hidden >> 2;
        uint2* p0 = reinterpret_cast<uint2*>(s0);
        uint2* p1 = reinterpret_cast<uint2*>(s1);
        uint2* p2 = reinterpret_cast<uint2*>(s2);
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
                float4 uv = pu1[i];
                if (pu2 != nullptr) {
                    float4 uv2 = pu2[i];
                    uv.x += uv2.x; uv.y += uv2.y; uv.z += uv2.z; uv.w += uv2.w;
                }
                float4 x0 = decode_bf16x4(p0[i]);
                float4 x1 = decode_bf16x4(p1[i]);
                float4 x2 = decode_bf16x4(p2[i]);
                float4 nx0 = make_float4(fmaf(g0, x0.x, w0 * uv.x), fmaf(g0, x0.y, w0 * uv.y), fmaf(g0, x0.z, w0 * uv.z), fmaf(g0, x0.w, w0 * uv.w));
                float4 nx1 = make_float4(fmaf(g1, x1.x, w1 * uv.x), fmaf(g1, x1.y, w1 * uv.y), fmaf(g1, x1.z, w1 * uv.z), fmaf(g1, x1.w, w1 * uv.w));
                float4 nx2 = make_float4(fmaf(g2, x2.x, w2 * uv.x), fmaf(g2, x2.y, w2 * uv.y), fmaf(g2, x2.z, w2 * uv.z), fmaf(g2, x2.w, w2 * uv.w));
                p0[i] = make_uint2(nc_pack_bf16x2_rne(nx0.x, nx0.y), nc_pack_bf16x2_rne(nx0.z, nx0.w));
                p1[i] = make_uint2(nc_pack_bf16x2_rne(nx1.x, nx1.y), nc_pack_bf16x2_rne(nx1.z, nx1.w));
                p2[i] = make_uint2(nc_pack_bf16x2_rne(nx2.x, nx2.y), nc_pack_bf16x2_rne(nx2.z, nx2.w));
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
                float4 w4a = pwa[i];
                float4 w4b = pwb[i];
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
        float nx0 = fmaf(g0, nc_bf16_load1(s0, d), w0 * u);
        float nx1 = fmaf(g1, nc_bf16_load1(s1, d), w1 * u);
        float nx2 = fmaf(g2, nc_bf16_load1(s2, d), w2 * u);
        nc_bf16_store1(s0, d, nx0); nc_bf16_store1(s1, d, nx1); nc_bf16_store1(s2, d, nx2);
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
        float x0 = nc_bf16_load1(s0, d), x1 = nc_bf16_load1(s1, d), x2 = nc_bf16_load1(s2, d);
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
    float a = a_raw_row[h] + dt_b;
    float sp = (a > 20.0f) ? a : log1pf(expf(a));
    float g = fmaxf(-a_log_exp * sp, decay_lower_bound);
    float decay = expf(g);

    s0.x *= decay; s0.y *= decay; s0.z *= decay; s0.w *= decay;
    s1.x *= decay; s1.y *= decay; s1.z *= decay; s1.w *= decay;
    s2.x *= decay; s2.y *= decay; s2.z *= decay; s2.w *= decay;
    s3.x *= decay; s3.y *= decay; s3.z *= decay; s3.w *= decay;

    const float* vp_base = tok_qkv + v_off_base;
    for (uint32_t p = 0u; p < num_householder; ++p) {
        size_t hp = static_cast<size_t>(h) * num_householder + p;
        const float4* kp_ptr = reinterpret_cast<const float4*>(tok_qkv + k_off_base + hp * 128u);
        float4 kv = kp_ptr[lane];
        float k2 = wave32_sum(fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w))));
        float kinv = rsqrtf(k2 + 1e-6f);
        kv.x *= kinv; kv.y *= kinv; kv.z *= kinv; kv.w *= kinv;

        float beta = 1.0f / (1.0f + expf(-b_raw_row[hp]));

        float p0 = wave32_sum(fmaf(s0.x, kv.x, fmaf(s0.y, kv.y, fmaf(s0.z, kv.z, s0.w * kv.w))));
        float p1 = wave32_sum(fmaf(s1.x, kv.x, fmaf(s1.y, kv.y, fmaf(s1.z, kv.z, s1.w * kv.w))));
        float p2 = wave32_sum(fmaf(s2.x, kv.x, fmaf(s2.y, kv.y, fmaf(s2.z, kv.z, s2.w * kv.w))));
        float p3 = wave32_sum(fmaf(s3.x, kv.x, fmaf(s3.y, kv.y, fmaf(s3.z, kv.z, s3.w * kv.w))));

        const float* vp = vp_base + hp * 64u + v0;
        float d0 = (vp[0] - p0) * beta;
        float d1 = (vp[1] - p1) * beta;
        float d2 = (vp[2] - p2) * beta;
        float d3 = (vp[3] - p3) * beta;

        s0.x = fmaf(d0, kv.x, s0.x); s0.y = fmaf(d0, kv.y, s0.y); s0.z = fmaf(d0, kv.z, s0.z); s0.w = fmaf(d0, kv.w, s0.w);
        s1.x = fmaf(d1, kv.x, s1.x); s1.y = fmaf(d1, kv.y, s1.y); s1.z = fmaf(d1, kv.z, s1.z); s1.w = fmaf(d1, kv.w, s1.w);
        s2.x = fmaf(d2, kv.x, s2.x); s2.y = fmaf(d2, kv.y, s2.y); s2.z = fmaf(d2, kv.z, s2.z); s2.w = fmaf(d2, kv.w, s2.w);
        s3.x = fmaf(d3, kv.x, s3.x); s3.y = fmaf(d3, kv.y, s3.y); s3.z = fmaf(d3, kv.z, s3.z); s3.w = fmaf(d3, kv.w, s3.w);
    }
}

// Grid: (num_heads, 4, 1), Block: 128.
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
        float4 qv = q_ptr[lane];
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

// Stage 1: Chunked WY Gated DeltaProduct Prefill (RDNA 4 16x16x16 FP16 WMMA).
// Computes exact FP32 WY factors `T = (I + A)^{-1}`, pre-decayed `k16 = K * exp(gc_last - gc_t)`,
// and causal-decayed `qk16 = mask(Q @ K^T * exp(gc_t - gc_u))` ONCE per chunk.
// Grid: (24, ceil(rows / 16), 1), Block: 128 (4 Wave32 warps). Static LDS = 41.0 KB (< 64 KB).
extern "C" __global__ void smalltide_nemochonk_gdp_chunk_wy_f32(
    _Float16* __restrict__ w16_out,
    _Float16* __restrict__ k16_out,
    float* __restrict__ u32_out,
    _Float16* __restrict__ q16_out,
    _Float16* __restrict__ qk16_out,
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
    const uint32_t nl = lane & 15u;
    const uint32_t half_ = lane >> 4;

    __shared__ _Float16 s_k16[M][136]; // 13,056 B (reused for beta*V in Step 6)
    __shared__ _Float16 s_q16[C][136]; //  4,352 B
    __shared__ float s_a[M][49];       //  9,408 B
    __shared__ float s_t[M][49];       //  9,408 B
    __shared__ _Float16 s_t16[M][56];  //  5,376 B
    __shared__ float s_gc_tok[C];      //     64 B
    __shared__ float s_exp_gc[C];      //     64 B
    __shared__ float s_kdec[C];        //     64 B
    __shared__ float s_beta[M];        //    192 B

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
            float4 kv = reinterpret_cast<const float4*>(x + Q_DIM)[hp * 32u + lane];
            float inv = rsqrtf(nc_gdp_dot(kv, kv) + 1e-6f);
            kv.x *= inv; kv.y *= inv; kv.z *= inv; kv.w *= inv;
            nc_half4 h4 = {(_Float16)kv.x, (_Float16)kv.y, (_Float16)kv.z, (_Float16)kv.w};
            reinterpret_cast<nc_half4*>(s_k16[m])[lane] = h4;
            if (lane == 0u) {
                float bv = b_raw[static_cast<size_t>(t) * (H * 3u) + hp];
                s_beta[m] = 1.0f / (1.0f + expf(-bv));
            }
        } else {
            nc_half4 z4 = {(_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f};
            reinterpret_cast<nc_half4*>(s_k16[m])[lane] = z4;
            if (lane == 0u) s_beta[m] = 0.0f;
        }
    }
    for (uint32_t lt = wid; lt < C; lt += 4u) {
        if (lt < n_tok) {
            uint32_t t = t0 + lt;
            const float* x = qkv_conv + static_cast<size_t>(t) * QKV_STRIDE;
            float4 qv = reinterpret_cast<const float4*>(x)[h * 32u + lane];
            float inv = rsqrtf(nc_gdp_dot(qv, qv) + 1e-6f) * 0.08838834764831845f;
            qv.x *= inv; qv.y *= inv; qv.z *= inv; qv.w *= inv;
            nc_half4 h4 = {(_Float16)qv.x, (_Float16)qv.y, (_Float16)qv.z, (_Float16)qv.w};
            reinterpret_cast<nc_half4*>(s_q16[lt])[lane] = h4;
            reinterpret_cast<nc_half4*>(q16_out + (static_cast<size_t>(t) * H + h) * 128u)[lane] = h4;
        } else {
            nc_half4 z4 = {(_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f};
            reinterpret_cast<nc_half4*>(s_q16[lt])[lane] = z4;
        }
    }
    __syncthreads();

    // 3a. WMMA `A[48, 48] = tril(beta * exp(gc_m - gc_u) * (K @ K^T))` (3x3 = 9 tiles across 4 warps).
    for (uint32_t tile = wid; tile < 9u; tile += 4u) {
        uint32_t mt = tile / 3u;
        uint32_t nt = tile - mt * 3u;
        uint32_t m0 = mt * 16u;
        uint32_t u0 = nt * 16u;
        uint32_t u = u0 + nl;
        if (mt < nt) {
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                s_a[m0 + half_ * 8u + i][u] = 0.0f;
            }
            continue;
        }
        st_float8 d = {};
        #pragma unroll
        for (uint32_t dk = 0u; dk < 128u; dk += 16u) {
            uint32_t k0 = dk + half_ * 8u;
            st_half8 af = as_half8(*reinterpret_cast<const uint4*>(&s_k16[m0 + nl][k0]));
            st_half8 bf = as_half8(*reinterpret_cast<const uint4*>(&s_k16[u0 + nl][k0]));
            d = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, d);
        }
        float gu = s_gc_tok[u / 3u];
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            uint32_t m = m0 + half_ * 8u + i;
            s_a[m][u] = (m < n_m && u < m) ? (s_beta[m] * expf(s_gc_tok[m / 3u] - gu) * d[i]) : 0.0f;
        }
    }

    // 3b. WMMA `QK[16, 48] = mask(Q[16, 128] @ K^T[128, 48] * exp(gc_t - gc_u))` (3 tiles across warps 0..2).
    if (wid < 3u) {
        uint32_t u0 = wid * 16u;
        st_float8 d = {};
        #pragma unroll
        for (uint32_t dk = 0u; dk < 128u; dk += 16u) {
            uint32_t k0 = dk + half_ * 8u;
            st_half8 af = as_half8(*reinterpret_cast<const uint4*>(&s_q16[nl][k0]));
            st_half8 bf = as_half8(*reinterpret_cast<const uint4*>(&s_k16[u0 + nl][k0]));
            d = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, d);
        }
        uint32_t u = u0 + nl;
        float gu = s_gc_tok[u / 3u];
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            uint32_t lt = half_ * 8u + i;
            if (lt < n_tok) {
                float val = (u <= lt * 3u + 2u && u < n_m) ? (d[i] * expf(s_gc_tok[lt] - gu)) : 0.0f;
                qk16_out[(static_cast<size_t>(t0 + lt) * H + h) * 48u + u] =
                    (_Float16)fminf(fmaxf(val, -65504.0f), 65504.0f);
            }
        }
    }
    __syncthreads();

    // 4. Exact FP32 forward substitution `T = (I + A)^{-1}` (`tid < 48`) CONCURRENTLY with:
    //    - writing pre-decayed `k16_out = K * exp(gc_last - gc_t)` for Stage 2, AND
    //    - scaling `s_k16[u][0..127]` in-place by `beta[u] * exp(gc[u])` for Step 5 (`tid >= 48`).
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
            s_t16[m][u] = (_Float16)fminf(fmaxf(val, -65504.0f), 65504.0f);
        }
    } else {
        uint32_t sid = tid - M;
        for (uint32_t idx = sid; idx < M * 32u; idx += (128u - M)) {
            uint32_t u = idx >> 5;
            uint32_t d4 = idx & 31u;
            if (u < n_m) {
                uint32_t lt = u / 3u;
                nc_half4 kv = reinterpret_cast<const nc_half4*>(s_k16[u])[d4];
                _Float16 hdec = (_Float16)s_kdec[lt];
                nc_half4 kdec_v = {kv[0] * hdec, kv[1] * hdec, kv[2] * hdec, kv[3] * hdec};
                reinterpret_cast<nc_half4*>(k16_out + (static_cast<size_t>(t0 * 3u + u) * H + h) * 128u)[d4] = kdec_v;
                _Float16 hs = (_Float16)(s_beta[u] * s_exp_gc[lt]);
                nc_half4 ksc_v = {kv[0] * hs, kv[1] * hs, kv[2] * hs, kv[3] * hs};
                reinterpret_cast<nc_half4*>(s_k16[u])[d4] = ksc_v;
            }
        }
    }
    __syncthreads();

    // 5. WMMA `W[48, 128] = T[48, 48] @ (beta*exp(gc)*K)[48, 128]` -> FP16 `w16_out`.
    // 3 M-tiles x 8 N-tiles = 24 tiles (6 tiles/warp).
    for (uint32_t tile = wid; tile < 24u; tile += 4u) {
        uint32_t mt = tile >> 3;
        uint32_t nt = tile & 7u;
        uint32_t m0 = mt * 16u;
        uint32_t col = nt * 16u + nl;
        st_float8 d = {};
        uint32_t k_lim = min(48u, (mt + 1u) * 16u);
        for (uint32_t du = 0u; du < k_lim; du += 16u) {
            st_half8 af = as_half8(*reinterpret_cast<const uint4*>(&s_t16[m0 + nl][du + half_ * 8u]));
            st_half8 bf;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                bf[j] = s_k16[du + half_ * 8u + j][col];
            }
            d = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, d);
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            uint32_t m = m0 + half_ * 8u + i;
            if (m < n_m) {
                w16_out[(static_cast<size_t>(t0 * 3u + m) * H + h) * 128u + col] =
                    (_Float16)fminf(fmaxf(d[i], -65504.0f), 65504.0f);
            }
        }
    }
    __syncthreads();

    // 6. Reuse `s_k16[0..47][0..63]` for FP16 `beta[u] * V[u, d]`, then WMMA `U = T @ (beta * V)` -> FP32 `u32_out`.
    for (uint32_t idx = tid; idx < M * 16u; idx += 128u) {
        uint32_t u = idx >> 4;
        uint32_t d4 = idx & 15u;
        if (u < n_m) {
            uint32_t lt = u / 3u;
            uint32_t j = u - lt * 3u;
            uint32_t t = t0 + lt;
            uint32_t hp = h * 3u + j;
            float4 vv = reinterpret_cast<const float4*>(
                qkv_conv + static_cast<size_t>(t) * QKV_STRIDE + V_OFF + hp * 64u)[d4];
            float bv = s_beta[u];
            nc_half4 h4 = {
                (_Float16)fminf(fmaxf(vv.x * bv, -65504.0f), 65504.0f),
                (_Float16)fminf(fmaxf(vv.y * bv, -65504.0f), 65504.0f),
                (_Float16)fminf(fmaxf(vv.z * bv, -65504.0f), 65504.0f),
                (_Float16)fminf(fmaxf(vv.w * bv, -65504.0f), 65504.0f)
            };
            reinterpret_cast<nc_half4*>(s_k16[u])[d4] = h4;
        } else {
            nc_half4 z4 = {(_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f};
            reinterpret_cast<nc_half4*>(s_k16[u])[d4] = z4;
        }
    }
    __syncthreads();

    // 3 M-tiles x 4 N-tiles = 12 tiles (3 tiles/warp).
    for (uint32_t tile = wid; tile < 12u; tile += 4u) {
        uint32_t mt = tile >> 2;
        uint32_t nt = tile & 3u;
        uint32_t m0 = mt * 16u;
        uint32_t col = nt * 16u + nl;
        st_float8 d = {};
        uint32_t k_lim = min(48u, (mt + 1u) * 16u);
        for (uint32_t du = 0u; du < k_lim; du += 16u) {
            st_half8 af = as_half8(*reinterpret_cast<const uint4*>(&s_t16[m0 + nl][du + half_ * 8u]));
            st_half8 bf;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                bf[j] = s_k16[du + half_ * 8u + j][col];
            }
            d = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, d);
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            uint32_t m = m0 + half_ * 8u + i;
            if (m < n_m) {
                u32_out[(static_cast<size_t>(t0 * 3u + m) * H + h) * 64u + col] = d[i];
            }
        }
    }
}

// Stage 2: Inter-chunk RDNA 4 WMMA recurrence (`C = 16` tokens = `M = 48` micro-steps, `V_TILE = 16`).
// Uses 16-row V-slices matching RDNA 4's native 16x16x16 WMMA tile (4 CTAs/head = 96 CTAs total,
// halving W/K/Q/QK global reads vs 8-row slices). Static LDS = 53.6 KB (< 64 KB RDNA 4 LDS).
// Grid: (24, 4, 1), Block: 128 (4 Wave32 warps).
extern "C" __global__ void smalltide_nemochonk_gdp_chunk_recur_f32(
    float* __restrict__ out,
    float* __restrict__ state_out,
    const float* __restrict__ state_in,
    const _Float16* __restrict__ w16_in,
    const _Float16* __restrict__ k16_in,
    const float* __restrict__ u32_in,
    const _Float16* __restrict__ q16_in,
    const _Float16* __restrict__ qk16_in,
    const float* __restrict__ gc_in,
    uint32_t rows
) {
    constexpr uint32_t H = 24u;
    constexpr uint32_t C = 16u;
    constexpr uint32_t M = 48u;

    const uint32_t h = blockIdx.x;
    const uint32_t v0 = blockIdx.y * 16u;
    if (h >= H || v0 >= 64u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t nl = lane & 15u;
    const uint32_t half_ = lane >> 4;

    __shared__ float s_S[16][132];        //  8,448 B
    __shared__ _Float16 s_Sf16[16][136];  //  4,352 B
    __shared__ _Float16 s_W[M][136];      // 13,056 B (reused for s_Q[16][136])
    __shared__ _Float16 s_K[M][136];      // 13,056 B (pre-decayed by Stage 1)
    __shared__ _Float16 s_Dt[16][56];     //  1,792 B (transposed D[48, 16] -> [16, 48] f16)
    __shared__ _Float16 s_QK[C][56];      //  1,792 B (causal-decayed Q@K^T [16, 48] f16)
    __shared__ float s_red[4][M][16];     // 12,288 B (4-warp split-K partial sums)
    __shared__ float s_gc[C];             //     64 B

    // Load initial state S[h, v0..v0+15, 0..127] into `s_S` and `s_Sf16` once.
    for (uint32_t idx = tid; idx < 16u * 32u; idx += 128u) {
        uint32_t v = idx >> 5;
        uint32_t d4 = idx & 31u;
        float4 sv = reinterpret_cast<const float4*>(state_in)[(static_cast<size_t>(h) * 64u + v0 + v) * 32u + d4];
        reinterpret_cast<float4*>(s_S[v])[d4] = sv;
        nc_half4 h4 = {
            (_Float16)fminf(fmaxf(sv.x, -65504.0f), 65504.0f),
            (_Float16)fminf(fmaxf(sv.y, -65504.0f), 65504.0f),
            (_Float16)fminf(fmaxf(sv.z, -65504.0f), 65504.0f),
            (_Float16)fminf(fmaxf(sv.w, -65504.0f), 65504.0f)
        };
        reinterpret_cast<nc_half4*>(s_Sf16[v])[d4] = h4;
    }
    __syncthreads();

    const uint32_t n_chunks = (rows + C - 1u) / C;
    for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
        const uint32_t t0 = ch * C;
        const uint32_t n_tok = min(C, rows - t0);
        const uint32_t n_m = n_tok * 3u;
        const uint32_t m0 = t0 * 3u;

        // 1. Load `s_gc`, `s_QK`, `W16 -> s_W`, and pre-decayed `K_dec16 -> s_K`.
        if (tid < C) {
            s_gc[tid] = (tid < n_tok) ? gc_in[(t0 + tid) * H + h] : 0.0f;
        }
        if (tid < 96u) {
            uint32_t lt = tid / 6u;
            uint32_t c8 = tid - lt * 6u;
            if (lt < n_tok) {
                reinterpret_cast<uint4*>(s_QK[lt])[c8] =
                    reinterpret_cast<const uint4*>(qk16_in + (static_cast<size_t>(t0 + lt) * H + h) * 48u)[c8];
            } else {
                reinterpret_cast<uint4*>(s_QK[lt])[c8] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        for (uint32_t idx = tid; idx < M * 16u; idx += 128u) {
            uint32_t m = idx >> 4;
            uint32_t c8 = idx & 15u;
            if (m < n_m) {
                reinterpret_cast<uint4*>(s_W[m])[c8] =
                    reinterpret_cast<const uint4*>(w16_in + (static_cast<size_t>(m0 + m) * H + h) * 128u)[c8];
                reinterpret_cast<uint4*>(s_K[m])[c8] =
                    reinterpret_cast<const uint4*>(k16_in + (static_cast<size_t>(m0 + m) * H + h) * 128u)[c8];
            } else {
                uint4 z = make_uint4(0u, 0u, 0u, 0u);
                reinterpret_cast<uint4*>(s_W[m])[c8] = z;
                reinterpret_cast<uint4*>(s_K[m])[c8] = z;
            }
        }
        __syncthreads();

        // 2. `D[48, 16] = U[48, 16] - W[48, 128] @ S^T[128, 16]` (4 warps split K=128 into 4x32).
        {
            uint32_t k_base = wid * 32u;
            #pragma unroll
            for (uint32_t mt = 0u; mt < 3u; ++mt) {
                st_float8 d = {};
                uint32_t mr0 = mt * 16u;
                #pragma unroll
                for (uint32_t dk = 0u; dk < 32u; dk += 16u) {
                    uint32_t k0 = k_base + dk + half_ * 8u;
                    st_half8 af = as_half8(*reinterpret_cast<const uint4*>(&s_W[mr0 + nl][k0]));
                    st_half8 bf = as_half8(*reinterpret_cast<const uint4*>(&s_Sf16[nl][k0]));
                    d = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, d);
                }
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    s_red[wid][mr0 + half_ * 8u + i][nl] = d[i];
                }
            }
        }
        __syncthreads();

        // Reduce `D = U - sum_w s_red[w]` into `s_Dt[v][m]` AND load `Q16[16, 128]` into `s_W[0..15]`.
        for (uint32_t idx = tid; idx < M * 16u; idx += 128u) {
            uint32_t m = idx >> 4;
            uint32_t v = idx & 15u;
            if (m < n_m) {
                float ws = s_red[0][m][v] + s_red[1][m][v] + s_red[2][m][v] + s_red[3][m][v];
                float uv = u32_in[(static_cast<size_t>(m0 + m) * H + h) * 64u + v0 + v];
                s_Dt[v][m] = (_Float16)fminf(fmaxf(uv - ws, -65504.0f), 65504.0f);
            } else {
                s_Dt[v][m] = (_Float16)0.0f;
            }
        }
        for (uint32_t idx = tid; idx < C * 16u; idx += 128u) {
            uint32_t lt = idx >> 4;
            uint32_t c8 = idx & 15u;
            if (lt < n_tok) {
                reinterpret_cast<uint4*>(s_W[lt])[c8] =
                    reinterpret_cast<const uint4*>(q16_in + (static_cast<size_t>(t0 + lt) * H + h) * 128u)[c8];
            } else {
                reinterpret_cast<uint4*>(s_W[lt])[c8] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // 3. `O_inter[16, 16] = Q[16, 128] @ S^T[128, 16]` (reads `s_Sf16` before Step 4b updates it).
        {
            uint32_t k_base = wid * 32u;
            st_float8 d = {};
            #pragma unroll
            for (uint32_t dk = 0u; dk < 32u; dk += 16u) {
                uint32_t k0 = k_base + dk + half_ * 8u;
                st_half8 af = as_half8(*reinterpret_cast<const uint4*>(&s_W[nl][k0]));
                st_half8 bf = as_half8(*reinterpret_cast<const uint4*>(&s_Sf16[nl][k0]));
                d = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, d);
            }
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                s_red[wid][half_ * 8u + i][nl] = d[i];
            }
        }

        // 4a. State update matmul `dS[128, 16] = K_dec^T[128, 48] @ D[48, 16]` into registers.
        st_float8 su[2];
        {
            uint32_t k_wbase = wid * 32u;
            #pragma unroll
            for (uint32_t kt = 0u; kt < 2u; ++kt) {
                uint32_t k0 = k_wbase + kt * 16u;
                st_float8 d = {};
                #pragma unroll
                for (uint32_t dm = 0u; dm < 48u; dm += 16u) {
                    st_half8 af;
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        af[j] = s_K[dm + half_ * 8u + j][k0 + nl];
                    }
                    st_half8 bf = as_half8(*reinterpret_cast<const uint4*>(&s_Dt[nl][dm + half_ * 8u]));
                    d = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, d);
                }
                su[kt] = d;
            }
        }
        __syncthreads();

        // 4b. Warp 0 computes `O = exp(gc_t)*O_inter + QK @ D`, while ALL 4 warps update `s_S` & `s_Sf16` in-place!
        if (wid == 0u) {
            st_float8 d = {};
            #pragma unroll
            for (uint32_t dm = 0u; dm < 48u; dm += 16u) {
                st_half8 af = as_half8(*reinterpret_cast<const uint4*>(&s_QK[nl][dm + half_ * 8u]));
                st_half8 bf = as_half8(*reinterpret_cast<const uint4*>(&s_Dt[nl][dm + half_ * 8u]));
                d = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, d);
            }
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                uint32_t lt = half_ * 8u + i;
                if (lt < n_tok) {
                    float eg = expf(s_gc[lt]);
                    float oi = (s_red[0][lt][nl] + s_red[1][lt][nl] + s_red[2][lt][nl] + s_red[3][lt][nl]) * eg;
                    out[(static_cast<size_t>(t0 + lt) * H + h) * 64u + v0 + nl] = oi + d[i];
                }
            }
        }
        {
            float decay_last = expf(s_gc[n_tok - 1u]);
            uint32_t k_wbase = wid * 32u;
            #pragma unroll
            for (uint32_t kt = 0u; kt < 2u; ++kt) {
                uint32_t k0 = k_wbase + kt * 16u;
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    uint32_t k = k0 + half_ * 8u + i;
                    float ns = fmaf(s_S[nl][k], decay_last, su[kt][i]);
                    s_S[nl][k] = ns;
                    s_Sf16[nl][k] = (_Float16)fminf(fmaxf(ns, -65504.0f), 65504.0f);
                }
            }
        }
        __syncthreads();
    }

    // Write final state S back to `state_out`.
    for (uint32_t idx = tid; idx < 16u * 32u; idx += 128u) {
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

// Grid: (ceil(rows * num_heads / 4), 1, 1), Block: 128.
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

// Grid: (ceil(rows / 4), 1, 1), Block: 128 (`dim <= 128`).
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

// Grid: (rows, 1, 1), Block: 256 (`dim > 128`).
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
                float4 v = x4[i];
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
                float4 wv = w4[i], bv = b4[i], v = vreg[k];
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
    for (uint32_t d = tid; d < dim; d += blockDim.x) sum += xp[d];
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
extern "C" __global__ void smalltide_nemochonk_dsa_kv_store_f32(
    uint8_t* __restrict__ k_cache,
    float* __restrict__ k_scales,
    uint8_t* __restrict__ v_cache,
    float* __restrict__ v_scales,
    _Float16* __restrict__ ik_cache,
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
    float km = nc_wave32_max(fabsf(kv));
    float vm = nc_wave32_max(fabsf(vv));
    if (lane == 0u) {
        s_kmax[wid] = km;
        s_vmax[wid] = vm;
    }

    if (wid == 0u) {
        const float4* ik4 = reinterpret_cast<const float4*>(ik_raw + static_cast<size_t>(r) * 128u);
        const float4* lw4 = reinterpret_cast<const float4*>(k_ln_w);
        const float4* lb4 = reinterpret_cast<const float4*>(k_ln_b);
        float4 iv = ik4[lane];
        float mean = wave32_sum((iv.x + iv.y) + (iv.z + iv.w)) * (1.0f / 128.0f);
        iv.x -= mean; iv.y -= mean; iv.z -= mean; iv.w -= mean;
        float var = wave32_sum(fmaf(iv.x, iv.x, fmaf(iv.y, iv.y, fmaf(iv.z, iv.z, iv.w * iv.w)))) * (1.0f / 128.0f);
        float inv = rsqrtf(var + ln_eps);
        float4 lw = lw4[lane];
        float4 lb = lb4[lane];
        _Float16* dst = ik_cache + static_cast<size_t>(phys_pos) * 128u + lane * 4u;
        dst[0] = (_Float16)fmaf(iv.x * inv, lw.x, lb.x);
        dst[1] = (_Float16)fmaf(iv.y * inv, lw.y, lb.y);
        dst[2] = (_Float16)fmaf(iv.z * inv, lw.z, lb.z);
        dst[3] = (_Float16)fmaf(iv.w * inv, lw.w, lb.w);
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

// Grid: (ceil((pos0 + rows) / 32), rows, 1), Block: 256.
extern "C" __global__ void smalltide_nemochonk_dsa_indexer_score_f32(
    float* __restrict__ scores_scratch,
    const float* __restrict__ q_idx,
    const float* __restrict__ w_idx_raw,
    const _Float16* __restrict__ ik_cache,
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
    float4 q0 = q4[0u * 32u + lane];
    float4 q1 = q4[1u * 32u + lane];
    float4 q2 = q4[2u * 32u + lane];
    float4 q3 = q4[3u * 32u + lane];

    const float inv_sqrt_512 = 0.04419417382415922f;
    const float* wp = w_idx_raw + static_cast<size_t>(r) * 4u;
    float w0 = wp[0] * inv_sqrt_512;
    float w1 = wp[1] * inv_sqrt_512;
    float w2 = wp[2] * inv_sqrt_512;
    float w3 = wp[3] * inv_sqrt_512;

    float* dst = scores_scratch + static_cast<size_t>(r) * score_stride;
    for (uint32_t j = 0u; j < 4u; ++j) {
        uint32_t s = s_base + j;
        if (s > pos) break;
        uint32_t phys_s = nc_kv_phys(page_table, s);
        const _Float16* kp = ik_cache + static_cast<size_t>(phys_s) * 128u + lane * 4u;
        float k0 = (float)kp[0], k1 = (float)kp[1], k2 = (float)kp[2], k3 = (float)kp[3];

        float d0 = wave32_sum(fmaf(q0.x, k0, fmaf(q0.y, k1, fmaf(q0.z, k2, q0.w * k3))));
        float d1 = wave32_sum(fmaf(q1.x, k0, fmaf(q1.y, k1, fmaf(q1.z, k2, q1.w * k3))));
        float d2 = wave32_sum(fmaf(q2.x, k0, fmaf(q2.y, k1, fmaf(q2.z, k2, q2.w * k3))));
        float d3 = wave32_sum(fmaf(q3.x, k0, fmaf(q3.y, k1, fmaf(q3.z, k2, q3.w * k3))));

        if (lane == 0u) {
            float sc = fmaf(w0, fmaxf(d0, 0.0f), fmaf(w1, fmaxf(d1, 0.0f), fmaf(w2, fmaxf(d2, 0.0f), w3 * fmaxf(d3, 0.0f))));
            dst[s] = sc;
        }
    }
}

// Grid: (rows, 1, 1), Block: 256.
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
    for (uint32_t s = tid; s < n_valid; s += 256u) {
        if (nc_float_to_asc_u32(sc[s]) > thresh_key) {
            uint32_t idx = atomicAdd(&s_write, 1u);
            if (idx < topk) dst[idx] = s;
        }
    }
    __syncthreads();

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
// Grid: (rows, n_q_heads / 16, num_splits), Block: 128.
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
    uint32_t nl = lane & 15u;
    uint32_t half_ = lane >> 4;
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

    __shared__ _Float16 s_q[16][256 + 8];
    __shared__ _Float16 s_kv[32][256 + 8];
    __shared__ uint32_t s_phys[32];
    __shared__ float s_ksc[32];
    __shared__ float s_vsc[32];
    __shared__ float s_part[4][16][32];
    __shared__ _Float16 s_p[16][32 + 8];
    __shared__ float s_rmax[16];
    __shared__ float s_rsum[16];
    __shared__ float s_alpha[16];

    {
        uint32_t h_local = tid >> 3;
        uint32_t col0 = (tid & 7u) * 32u;
        bool valid_h = (h_base + h_local) < n_q_heads;
        const float4* q4 = reinterpret_cast<const float4*>(
            q + (static_cast<size_t>(r) * n_q_heads + (valid_h ? (h_base + h_local) : 0u)) * 256u + col0
        );
        _Float16* dq = &s_q[h_local][col0];
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            float4 v = valid_h ? q4[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            dq[i * 4u + 0u] = (_Float16)fminf(fmaxf(v.x, -65504.0f), 65504.0f);
            dq[i * 4u + 1u] = (_Float16)fminf(fmaxf(v.y, -65504.0f), 65504.0f);
            dq[i * 4u + 2u] = (_Float16)fminf(fmaxf(v.z, -65504.0f), 65504.0f);
            dq[i * 4u + 3u] = (_Float16)fminf(fmaxf(v.w, -65504.0f), 65504.0f);
        }
    }
    if (tid < 16u) {
        s_rmax[tid] = -3.4028234e38f;
        s_rsum[tid] = 0.0f;
    }

    st_float8 o_acc[4];
    #pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) o_acc[nt] = (st_float8){};

    const uint32_t* topk_row = is_sparse ? (topk_indices + static_cast<size_t>(r) * topk) : nullptr;
    __syncthreads();

    uint32_t kv_row = tid >> 2;
    uint32_t kv_col0 = (tid & 3u) * 64u;

    for (uint32_t kt = tile_start; kt < tile_end; ++kt) {
        uint32_t i0 = kt << 5;
        if (tid < 32u) {
            uint32_t ki = i0 + tid;
            if (ki < n_keys) {
                uint32_t kv_pos = is_sparse ? topk_row[ki] : ki;
                uint32_t phys = nc_kv_phys(page_table, kv_pos);
                s_phys[tid] = phys;
                s_ksc[tid] = k_scales[phys];
                s_vsc[tid] = v_scales[phys];
            } else {
                s_phys[tid] = 0xFFFFFFFFu;
                s_ksc[tid] = 0.0f;
                s_vsc[tid] = 0.0f;
            }
        }
        __syncthreads();

        {
            uint32_t phys = s_phys[kv_row];
            _Float16* dkv = &s_kv[kv_row][kv_col0];
            if (phys == 0xFFFFFFFFu) {
                uint4* z4 = reinterpret_cast<uint4*>(dkv);
                uint4 z = make_uint4(0u, 0u, 0u, 0u);
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) z4[i] = z;
            } else {
                const uint4* src4 = reinterpret_cast<const uint4*>(k_cache + static_cast<size_t>(phys) * 256u + kv_col0);
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    uint4 w = src4[i];
                    float4 d0 = decode_fp8x4(w.x), d1 = decode_fp8x4(w.y);
                    float4 d2 = decode_fp8x4(w.z), d3 = decode_fp8x4(w.w);
                    uint32_t o = i * 16u;
                    dkv[o + 0u] = (_Float16)d0.x; dkv[o + 1u] = (_Float16)d0.y; dkv[o + 2u] = (_Float16)d0.z; dkv[o + 3u] = (_Float16)d0.w;
                    dkv[o + 4u] = (_Float16)d1.x; dkv[o + 5u] = (_Float16)d1.y; dkv[o + 6u] = (_Float16)d1.z; dkv[o + 7u] = (_Float16)d1.w;
                    dkv[o + 8u] = (_Float16)d2.x; dkv[o + 9u] = (_Float16)d2.y; dkv[o + 10u] = (_Float16)d2.z; dkv[o + 11u] = (_Float16)d2.w;
                    dkv[o + 12u] = (_Float16)d3.x; dkv[o + 13u] = (_Float16)d3.y; dkv[o + 14u] = (_Float16)d3.z; dkv[o + 15u] = (_Float16)d3.w;
                }
            }
        }
        __syncthreads();

        st_float8 s_tile0 = {}, s_tile1 = {};
        #pragma unroll
        for (uint32_t dk = 0u; dk < 64u; dk += 16u) {
            uint32_t k0 = d_base + dk + half_ * 8u;
            st_half8 qf = as_half8(*reinterpret_cast<const uint4*>(&s_q[nl][k0]));
            st_half8 kf0 = as_half8(*reinterpret_cast<const uint4*>(&s_kv[nl][k0]));
            st_half8 kf1 = as_half8(*reinterpret_cast<const uint4*>(&s_kv[16u + nl][k0]));
            s_tile0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(qf, kf0, s_tile0);
            s_tile1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(qf, kf1, s_tile1);
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            uint32_t mi = half_ * 8u + i;
            s_part[wid][mi][nl] = s_tile0[i];
            s_part[wid][mi][16u + nl] = s_tile1[i];
        }
        __syncthreads();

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
                s_p[tid][j] = (_Float16)p;
            }
            s_rmax[tid] = new_max;
            s_rsum[tid] = fmaf(s_rsum[tid], alpha, rsum);
            s_alpha[tid] = alpha;
        }
        __syncthreads();

        {
            uint32_t phys = s_phys[kv_row];
            _Float16* dkv = &s_kv[kv_row][kv_col0];
            if (phys == 0xFFFFFFFFu) {
                uint4* z4 = reinterpret_cast<uint4*>(dkv);
                uint4 z = make_uint4(0u, 0u, 0u, 0u);
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) z4[i] = z;
            } else {
                float vsc = s_vsc[kv_row];
                const uint4* src4 = reinterpret_cast<const uint4*>(v_cache + static_cast<size_t>(phys) * 256u + kv_col0);
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    uint4 w = src4[i];
                    uint32_t ww[4] = {w.x, w.y, w.z, w.w};
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        float4 d = decode_fp8x4(ww[j]);
                        uint32_t o = i * 16u + j * 4u;
                        dkv[o + 0u] = (_Float16)fminf(fmaxf(d.x * vsc, -65504.0f), 65504.0f);
                        dkv[o + 1u] = (_Float16)fminf(fmaxf(d.y * vsc, -65504.0f), 65504.0f);
                        dkv[o + 2u] = (_Float16)fminf(fmaxf(d.z * vsc, -65504.0f), 65504.0f);
                        dkv[o + 3u] = (_Float16)fminf(fmaxf(d.w * vsc, -65504.0f), 65504.0f);
                    }
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            float al = s_alpha[half_ * 8u + i];
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                o_acc[nt][i] *= al;
            }
        }
        for (uint32_t kp = 0u; kp < 32u; kp += 16u) {
            st_half8 pa = as_half8(*reinterpret_cast<const uint4*>(&s_p[nl][kp + half_ * 8u]));
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                st_half8 vf;
                uint32_t col = d_base + (nt << 4) + nl;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    vf[j] = s_kv[kp + half_ * 8u + j][col];
                }
                o_acc[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(pa, vf, o_acc[nt]);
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
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            uint32_t hl = half_ * 8u + i;
            if (h_base + hl < n_q_heads) {
                size_t pidx = (static_cast<size_t>(r) * n_q_heads + (h_base + hl)) * num_splits + sp;
                float* dst = part_o + pidx * 256u + d_base;
                #pragma unroll
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    dst[(nt << 4) + nl] = o_acc[nt][i];
                }
            }
        }
    } else {
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            uint32_t hl = half_ * 8u + i;
            if (h_base + hl < n_q_heads) {
                float inv = (s_rsum[hl] > 0.0f) ? (1.0f / s_rsum[hl]) : 0.0f;
                float* dst = out + (static_cast<size_t>(r) * n_q_heads + (h_base + hl)) * 256u + d_base;
                #pragma unroll
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    dst[(nt << 4) + nl] = o_acc[nt][i] * inv;
                }
            }
        }
    }
}

// Grid: (n_q_heads, rows, 1), Block: 64.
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
            if (part_l[base + sp] > 0.0f) gmax = fmaxf(gmax, part_m[base + sp]);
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

// Grid: (ceil(rows / 4), 1, 1), Block: 128.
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
        float lv = lr[e];
        float sv = 1.0f / (1.0f + expf(-lv));
        float bv = router_biases[e];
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
        for (int off = 16; off > 0; off >>= 1) {
            float oc = __shfl_xor(best_c, off, 32);
            uint32_t oe = __shfl_xor(best_e, off, 32);
            float os = __shfl_xor(best_s, off, 32);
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
            : __hip_atomic_load(reinterpret_cast<uint64_t*>(mapped_ring), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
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
        __hip_atomic_store(reinterpret_cast<uint32_t*>(slot + 16u), mc, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(reinterpret_cast<uint32_t*>(slot + 20u), rows, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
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
        __threadfence_system();
        __syncthreads();
    } else {
        __threadfence_system();
        __syncthreads();
    }

    if (tid == 0u) {
        __hip_atomic_store(reinterpret_cast<uint64_t*>(slot + 0u), s_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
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
            : __hip_atomic_load(const_cast<uint32_t*>(reinterpret_cast<const uint32_t*>(slot + 16u)), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        s_mc = mc;
        if (mc > 0u) {
            uint64_t seq = (step_seq != 0ull)
                ? step_seq
                : __hip_atomic_load(const_cast<uint64_t*>(reinterpret_cast<const uint64_t*>(mapped_ring)), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            const uint64_t* done_ptr = reinterpret_cast<const uint64_t*>(slot + 8u);
            const uint32_t* abort_ptr = reinterpret_cast<const uint32_t*>(slot + 24u);
            uint32_t spins = 0u;
            while (__hip_atomic_load(const_cast<uint64_t*>(done_ptr), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
                __builtin_amdgcn_s_sleep(2);
                if ((++spins & 63u) == 0u) {
                    if (__hip_atomic_load(const_cast<uint32_t*>(abort_ptr), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0u || spins > 1500000u) {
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
    if ((tid & 31u) == 0u) {
        (void)__hip_atomic_load(const_cast<uint64_t*>(reinterpret_cast<const uint64_t*>(slot + 8u)), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    if (tid < mc) {
        s_pairs[tid] = *reinterpret_cast<const volatile uint16_t*>(slot + 832u + tid * 2u);
    }
    __syncthreads();

    uint32_t h4 = hidden >> 2;
    const volatile float4* src_base = reinterpret_cast<const volatile float4*>(slot + 21568u);
    float4* dst_base = reinterpret_cast<float4*>(moe_tmp);
    for (uint32_t m = 0u; m < mc; ++m) {
        uint32_t dst_slot = static_cast<uint32_t>(s_pairs[m]);
        const volatile float4* src = src_base + static_cast<size_t>(m) * h4;
        float4* dst = dst_base + static_cast<size_t>(dst_slot) * h4;
        for (uint32_t i = tid; i < h4; i += blockDim.x) {
            float4 v;
            v.x = src[i].x; v.y = src[i].y; v.z = src[i].z; v.w = src[i].w;
            dst[i] = v;
        }
    }
}

// Grid: (1 + extra_f16_blocks, 1, 1), Block: 512.
extern "C" __global__ void smalltide_nemochonk_moe_group_512(
    uint32_t* __restrict__ desc,
    const uint32_t* __restrict__ route,
    const uint32_t* __restrict__ slot_table,
    _Float16* __restrict__ x16,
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
            uint32_t n = rows * hidden;
            uint32_t i = (blockIdx.x - 1u) * 512u * 4u + tid * 4u;
            for (; i + 3u < n; i += (gridDim.x - 1u) * 512u * 4u) {
                float4 fv = reinterpret_cast<const float4*>(z_in)[i >> 2];
                x16[i + 0u] = (_Float16)fv.x; x16[i + 1u] = (_Float16)fv.y;
                x16[i + 2u] = (_Float16)fv.z; x16[i + 3u] = (_Float16)fv.w;
            }
            for (; i < n; ++i) x16[i] = (_Float16)z_in[i];
            return;
        }
    } else {
        uint32_t n = rows * hidden;
        for (uint32_t i = tid * 4u; i < n; i += 512u * 4u) {
            if (i + 3u < n) {
                float4 fv = reinterpret_cast<const float4*>(z_in)[i >> 2];
                x16[i + 0u] = (_Float16)fv.x; x16[i + 1u] = (_Float16)fv.y;
                x16[i + 2u] = (_Float16)fv.z; x16[i + 3u] = (_Float16)fv.w;
            } else {
                for (uint32_t j = i; j < n; ++j) x16[j] = (_Float16)z_in[j];
            }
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
        uint32_t wu = __shfl_up(w_inc, d, 32);
        uint32_t ou = __shfl_up(o_inc, d, 32);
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

// Fused `router_topk10` + `z_in -> x16` cast + `moe_group_512` in ONE 512-thread CTA (`rows <= 16`, `num_experts == 512`).
// Eliminates 1 launch & global round-trip of `route` per MoE layer on decode/verify (`rows = 1..16`).
// Grid: (1, 1, 1), Block: 512 (16 Wave32 warps, warp `r` handles row `r`'s top-10 selection).
extern "C" __global__ __launch_bounds__(512) void smalltide_nemochonk_router_topk10_group_512_f32(
    uint32_t* __restrict__ desc,
    uint32_t* __restrict__ route,
    _Float16* __restrict__ x16,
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
    uint32_t n_launch_work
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

    {
        uint32_t n4 = (rows * hidden) >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(z_in);
        nc_half4* dst4 = reinterpret_cast<nc_half4*>(x16);
        for (uint32_t i = tid; i < n4; i += 512u) {
            float4 fv = x4[i];
            nc_half4 h4 = {(_Float16)fv.x, (_Float16)fv.y, (_Float16)fv.z, (_Float16)fv.w};
            dst4[i] = h4;
        }
    }

    if (wid < rows) {
        float my_s[16];
        float my_sel[16];
        const float* lr = logits + static_cast<size_t>(wid) * 512u;
        const bool logit_bias = (bias_in_logit_space != 0u);
        #pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            uint32_t e = lane + j * 32u;
            float lv = lr[e];
            float bv = router_biases[e];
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
                float oc = __shfl_xor(best_c, off, 32);
                uint32_t oe = __shfl_xor(best_e, off, 32);
                float os = __shfl_xor(best_s, off, 32);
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

    uint32_t slot = slot_table[tid];
    s_slot[tid] = slot;
    uint32_t c = (slot != 0xFFFFFFFFu) ? s_cnt[tid] : 0u;
    uint32_t nw = (c + 15u) >> 4;

    uint32_t w_inc = nw, o_inc = c;
    #pragma unroll
    for (uint32_t d = 1u; d < 32u; d <<= 1u) {
        uint32_t wu = __shfl_up(w_inc, d, 32);
        uint32_t ou = __shfl_up(o_inc, d, 32);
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
            uint32_t wu = __shfl_up(w_sc, d, 32);
            uint32_t ou = __shfl_up(o_sc, d, 32);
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
        if (e < 512u && s_slot[e] != 0xFFFFFFFFu) {
            uint32_t pos = atomicAdd(&s_cur[e], 1u);
            pairs[pos] = tid;
        }
    }
}

template <bool IS_W1>
__device__ __forceinline__ void nc_moe_mxfp4_body(
    void* __restrict__ out_ptr,
    const _Float16* __restrict__ x16,
    const uint8_t* __restrict__ pool,
    const uint32_t* __restrict__ work,
    const uint32_t* __restrict__ pairs,
    uint64_t slab_stride,
    uint32_t K,
    uint32_t N,
    uint32_t top_k,
    uint16_t* __restrict__ nz_bm16 = nullptr,
    float sparse_eps = 0.0f,
    uint32_t pair_off = 0u,
    uint32_t n0_base_override = 0xFFFFFFFFu
) {
    uint32_t wi = blockIdx.x;
    uint32_t slot = work[wi * 4u + 0u];
    uint32_t p0 = work[wi * 4u + 1u] + pair_off;
    uint32_t np_all = work[wi * 4u + 2u];
    if (pair_off >= np_all) return;
    uint32_t np = min(16u, np_all - pair_off);

    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;

    __shared__ uint32_t s_pairs[16];
    if (tid < np && tid < 16u) s_pairs[tid] = pairs[p0 + tid];
    __syncthreads();

    if (wid >= 4u) return;
    uint32_t n0_base = (n0_base_override != 0xFFFFFFFFu) ? n0_base_override : (blockIdx.y * 64u);
    uint32_t n0 = n0_base + wid * 16u;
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
        const _Float16* xp = x16 + static_cast<size_t>(x_row) * K;

        uint32_t row_sub = lane >> 1;
        uint32_t sub = lane & 1u;
        uint32_t out_row = n0 + row_sub;
        float acc = 0.0f;
        if (out_row < N) {
            const uint4* wv = reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(out_row) * wrow);
            const uint8_t* sv = s_base + static_cast<size_t>(out_row) * srow;
            uint32_t n_blk = K >> 5;
            for (uint32_t b = sub; b < n_blk; b += 2u) {
                uint4 w16 = wv[b];
                float bs = decode_ue8m0(sv[b]);
                const _Float16* xb = xp + (b << 5);

                float dot = 0.0f;
                uint32_t ww[4] = {w16.x, w16.y, w16.z, w16.w};
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    float4 ev, od;
                    e2m1x8(ww[j], ev, od);
                    const _Float16* xj = xb + j * 8u;
                    dot = fmaf(ev.x, (float)xj[0], fmaf(od.x, (float)xj[1], dot));
                    dot = fmaf(ev.y, (float)xj[2], fmaf(od.y, (float)xj[3], dot));
                    dot = fmaf(ev.z, (float)xj[4], fmaf(od.z, (float)xj[5], dot));
                    dot = fmaf(ev.w, (float)xj[6], fmaf(od.w, (float)xj[7], dot));
                }
                acc = fmaf(dot, bs, acc);
            }
        }
        acc += __shfl_xor(acc, 1, 32);
        float out_val = 0.0f;
        if (sub == 0u && out_row < N) {
            if constexpr (IS_W1) {
                out_val = nc_clamped_relu2(acc, 16.0f);
                if (out_val <= sparse_eps) out_val = 0.0f;
                _Float16* dst = reinterpret_cast<_Float16*>(out_ptr);
                dst[static_cast<size_t>(q0) * N + out_row] = (_Float16)out_val;
            } else {
                float* dst = reinterpret_cast<float*>(out_ptr);
                dst[static_cast<size_t>(q0) * N + out_row] = acc;
            }
        }
        if constexpr (IS_W1) {
            if (nz_bm16 != nullptr && N == 4096u) {
                uint32_t b32 = static_cast<uint32_t>(__ballot(sub == 0u && out_row < N && out_val > sparse_eps));
                if (lane == 0u) {
                    uint16_t m16 = 0u;
                    #pragma unroll
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        m16 |= static_cast<uint16_t>(((b32 >> (j * 2u)) & 1u) << j);
                    }
                    nz_bm16[static_cast<size_t>(wi) * 256u + blockIdx.y * 4u + wid] = m16;
                }
            }
        }
        return;
    }

    // np >= 2: gfx12 WMMA path D = X @ W^T
    uint32_t nl = lane & 15u;
    uint32_t half_ = lane >> 4;
    uint32_t out_col = n0 + nl;
    bool b_ok = out_col < N;
    const uint8_t* w_row = w_base + static_cast<size_t>(b_ok ? out_col : 0u) * wrow;
    const uint8_t* s_row = s_base + static_cast<size_t>(b_ok ? out_col : 0u) * srow;

    uint32_t m_row = nl;
    bool a_ok = m_row < np;
    uint32_t xrow = a_ok ? (IS_W1 ? (s_pairs[m_row] / top_k) : s_pairs[m_row]) : 0u;
    const _Float16* ar = x16 + static_cast<size_t>(xrow) * K;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    st_float8 c = {};
    uint32_t n_blk = K >> 5;
    for (uint32_t b = 0u; b < n_blk; ++b) {
        uint32_t k = b << 5;
        uint2 w = b_ok ? *reinterpret_cast<const uint2*>(w_row + (k >> 1) + half_ * 8u) : make_uint2(0u, 0u);
        float s = b_ok ? decode_ue8m0(s_row[b]) : 0.0f;
        const uint4* ap = reinterpret_cast<const uint4*>(ar + k + half_ * 16u);
        uint4 av0 = a_ok ? ap[0] : zero4;
        uint4 av1 = a_ok ? ap[1] : zero4;

        st_float8 t = {};
        t = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(as_half8(av0), nc_e2m1x8_half8(w.x), t);
        t = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(as_half8(av1), nc_e2m1x8_half8(w.y), t);
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            c[i] = fmaf(t[i], s, c[i]);
        }
    }

    bool any_act = false;
    if (b_ok) {
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            uint32_t mm = half_ * 8u + i;
            if (mm < np) {
                size_t dst_idx = static_cast<size_t>(s_pairs[mm]) * N + out_col;
                if constexpr (IS_W1) {
                    float v = nc_clamped_relu2(c[i], 16.0f);
                    if (v <= sparse_eps) v = 0.0f;
                    else any_act = true;
                    reinterpret_cast<_Float16*>(out_ptr)[dst_idx] = (_Float16)v;
                } else {
                    reinterpret_cast<float*>(out_ptr)[dst_idx] = c[i];
                }
            }
        }
    }
    if constexpr (IS_W1) {
        if (nz_bm16 != nullptr && np <= 4u && N == 4096u) {
            uint32_t b32 = static_cast<uint32_t>(__ballot(half_ == 0u && b_ok && any_act));
            if (lane == 0u) {
                nz_bm16[static_cast<size_t>(wi) * 256u + blockIdx.y * 4u + wid] =
                    static_cast<uint16_t>(b32 & 0xFFFFu);
            }
        }
    }
}

// Grid: (n_launch_work, ceil(inter / 64), 1), Block: 128.
extern "C" __global__ void smalltide_nemochonk_moe_w1_mxfp4_grouped(
    _Float16* __restrict__ mid16,
    const _Float16* __restrict__ x16,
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

// Bitmask-emitting W1 (`np <= 4`, `inter == 4096`): writes 512B active-neuron bitmask per work item
// so all Y-blocks of W2 skip zero neurons BEFORE scanning `mid16`.
// Grid: (n_launch_work, ceil(inter / 64), 1), Block: 128.
extern "C" __global__ void smalltide_nemochonk_moe_w1_mxfp4_grouped_bm(
    _Float16* __restrict__ mid16,
    const _Float16* __restrict__ x16,
    const uint8_t* __restrict__ pool,
    const uint32_t* __restrict__ work,
    const uint32_t* __restrict__ pairs,
    uint16_t* __restrict__ nz_bm16,
    uint64_t slab_stride,
    uint32_t hidden,
    uint32_t inter,
    uint32_t top_k,
    float sparse_eps
) {
    nc_moe_mxfp4_body<true>(mid16, x16, pool, work, pairs, slab_stride, hidden, inter, top_k, nz_bm16, sparse_eps);
}

// Zero-atomic Sparse Neuron-Major W2 engine (`hdr->_reserved[0] == 1`) for RDNA 4 Wave32.
// 1:1 parity with `nc_moe_w2_neuron_major_sparse` in `nemochonk_ops.cuh` (Grid y = ceil(hidden / 64), Block = 256).
__device__ __forceinline__ void nc_moe_w2_neuron_major_sparse(
    float* __restrict__ tmp,
    const _Float16* __restrict__ mid16,
    const uint8_t* __restrict__ slab,
    const ExpertSlabHeaderGpu* __restrict__ hdr,
    const uint32_t* __restrict__ exp_pairs,
    uint32_t np,
    uint32_t hidden,
    uint32_t inter,
    const uint16_t* __restrict__ nz_bm16_wi = nullptr,
    uint32_t tile_col0_override = 0xFFFFFFFFu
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
    uint32_t tile_col0 = (tile_col0_override != 0xFFFFFFFFu) ? tile_col0_override : (blockIdx.y * 64u);
    uint32_t col_out = tile_col0 + col_tid * 8u;
    bool col_ok = (col_out < hidden);
    size_t w2_col_off = static_cast<size_t>(col_out >> 1);
    size_t s2_col_off = static_cast<size_t>(col_out);

    for (uint32_t r_base = 0u; r_base < np; r_base += 4u) {
        uint32_t r_cnt = min(4u, np - r_base);
        uint32_t q0 = exp_pairs[r_base + 0u];
        uint32_t q1 = (r_cnt > 1u) ? exp_pairs[r_base + 1u] : q0;
        uint32_t q2 = (r_cnt > 2u) ? exp_pairs[r_base + 2u] : q0;
        uint32_t q3 = (r_cnt > 3u) ? exp_pairs[r_base + 3u] : q0;

        const _Float16* mid0 = mid16 + static_cast<size_t>(q0) * inter;
        const _Float16* mid1 = mid16 + static_cast<size_t>(q1) * inter;
        const _Float16* mid2 = mid16 + static_cast<size_t>(q2) * inter;
        const _Float16* mid3 = mid16 + static_cast<size_t>(q3) * inter;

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
                mask16 = static_cast<uint32_t>(nz_bm16_wi[tid]);
            } else if (k_rel < chunk_len) {
                uint32_t k_abs = k_chunk + k_rel;
                #pragma unroll
                for (uint32_t u = 0u; u < 2u; ++u) {
                    uint32_t off = u * 8u;
                    if (k_rel + off < chunk_len) {
                        uint4 om = *reinterpret_cast<const uint4*>(mid0 + k_abs + off);
                        if (r_cnt > 1u) {
                            uint4 v = *reinterpret_cast<const uint4*>(mid1 + k_abs + off);
                            om.x |= v.x; om.y |= v.y; om.z |= v.z; om.w |= v.w;
                        }
                        if (r_cnt > 2u) {
                            uint4 v = *reinterpret_cast<const uint4*>(mid2 + k_abs + off);
                            om.x |= v.x; om.y |= v.y; om.z |= v.z; om.w |= v.w;
                        }
                        if (r_cnt > 3u) {
                            uint4 v = *reinterpret_cast<const uint4*>(mid3 + k_abs + off);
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
                uint32_t u = __shfl_up(warp_inc, d, 32);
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
                    // Exact factored UE8M0 group scaling (0 inner-loop fmuls) + 4-ahead w2 prefetch.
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
                            decode_sc8(*reinterpret_cast<const uint2*>(s2_base + static_cast<size_t>(g) * s2_g_stride + s2_col_off));
                        }
                        float4 ev, od;
                        e2m1x8(w8, ev, od);
                        g0[0] = fmaf(m0, ev.x, g0[0]); g0[1] = fmaf(m0, od.x, g0[1]);
                        g0[2] = fmaf(m0, ev.y, g0[2]); g0[3] = fmaf(m0, od.y, g0[3]);
                        g0[4] = fmaf(m0, ev.z, g0[4]); g0[5] = fmaf(m0, od.z, g0[5]);
                        g0[6] = fmaf(m0, ev.w, g0[6]); g0[7] = fmaf(m0, od.w, g0[7]);
                    };
                    uint32_t idx = w_beg;
                    for (; idx + 15u < w_end; idx += 16u) {
                        uint32_t ka = k_chunk + static_cast<uint32_t>(smem.nz_k[idx + sub]);
                        uint32_t kb = k_chunk + static_cast<uint32_t>(smem.nz_k[idx + 4u + sub]);
                        uint32_t kc = k_chunk + static_cast<uint32_t>(smem.nz_k[idx + 8u + sub]);
                        uint32_t kd = k_chunk + static_cast<uint32_t>(smem.nz_k[idx + 12u + sub]);
                        uint32_t wa = *reinterpret_cast<const uint32_t*>(w2_base + static_cast<size_t>(ka) * w2_k_stride + w2_col_off);
                        uint32_t wb = *reinterpret_cast<const uint32_t*>(w2_base + static_cast<size_t>(kb) * w2_k_stride + w2_col_off);
                        uint32_t wc = *reinterpret_cast<const uint32_t*>(w2_base + static_cast<size_t>(kc) * w2_k_stride + w2_col_off);
                        uint32_t wd = *reinterpret_cast<const uint32_t*>(w2_base + static_cast<size_t>(kd) * w2_k_stride + w2_col_off);
                        float ma = static_cast<float>(mid0[ka]);
                        float mb = static_cast<float>(mid0[kb]);
                        float mc = static_cast<float>(mid0[kc]);
                        float md = static_cast<float>(mid0[kd]);
                        accum_single(wa, ka, ma);
                        accum_single(wb, kb, mb);
                        accum_single(wc, kc, mc);
                        accum_single(wd, kd, md);
                    }
                    for (; idx < w_end; idx += 4u) {
                        uint32_t my_i = idx + sub;
                        if (my_i < w_end) {
                            uint32_t k = k_chunk + static_cast<uint32_t>(smem.nz_k[my_i]);
                            uint32_t w8 = *reinterpret_cast<const uint32_t*>(w2_base + static_cast<size_t>(k) * w2_k_stride + w2_col_off);
                            float m0 = static_cast<float>(mid0[k]);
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
                            decode_sc8(*reinterpret_cast<const uint2*>(s2_base + static_cast<size_t>(g) * s2_g_stride + s2_col_off));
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
                    for (; idx + 7u < w_end; idx += 8u) {
                        uint32_t ka = k_chunk + static_cast<uint32_t>(smem.nz_k[idx + sub]);
                        uint32_t kb = k_chunk + static_cast<uint32_t>(smem.nz_k[idx + 4u + sub]);
                        uint32_t wa = *reinterpret_cast<const uint32_t*>(w2_base + static_cast<size_t>(ka) * w2_k_stride + w2_col_off);
                        uint32_t wb = *reinterpret_cast<const uint32_t*>(w2_base + static_cast<size_t>(kb) * w2_k_stride + w2_col_off);
                        accum_multi(wa, ka,
                            static_cast<float>(mid0[ka]), static_cast<float>(mid1[ka]),
                            (r_cnt > 2u) ? static_cast<float>(mid2[ka]) : 0.0f,
                            (r_cnt > 3u) ? static_cast<float>(mid3[ka]) : 0.0f);
                        accum_multi(wb, kb,
                            static_cast<float>(mid0[kb]), static_cast<float>(mid1[kb]),
                            (r_cnt > 2u) ? static_cast<float>(mid2[kb]) : 0.0f,
                            (r_cnt > 3u) ? static_cast<float>(mid3[kb]) : 0.0f);
                    }
                    for (; idx < w_end; idx += 4u) {
                        uint32_t my_i = idx + sub;
                        if (my_i < w_end) {
                            uint32_t k = k_chunk + static_cast<uint32_t>(smem.nz_k[my_i]);
                            uint32_t w8 = *reinterpret_cast<const uint32_t*>(w2_base + static_cast<size_t>(k) * w2_k_stride + w2_col_off);
                            accum_multi(w8, k,
                                static_cast<float>(mid0[k]), static_cast<float>(mid1[k]),
                                (r_cnt > 2u) ? static_cast<float>(mid2[k]) : 0.0f,
                                (r_cnt > 3u) ? static_cast<float>(mid3[k]) : 0.0f);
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
                uint32_t qr = exp_pairs[r_base + r];
                *reinterpret_cast<float4*>(tmp + static_cast<size_t>(qr) * hidden + out_c) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            if (r_base + 4u < np) __syncthreads();
            continue;
        }

        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            acc0[j] += __shfl_xor(acc0[j], 8, 32);
            acc0[j] += __shfl_xor(acc0[j], 16, 32);
            if (r_cnt > 1u) {
                acc1[j] += __shfl_xor(acc1[j], 8, 32);
                acc1[j] += __shfl_xor(acc1[j], 16, 32);
            }
            if (r_cnt > 2u) {
                acc2[j] += __shfl_xor(acc2[j], 8, 32);
                acc2[j] += __shfl_xor(acc2[j], 16, 32);
            }
            if (r_cnt > 3u) {
                acc3[j] += __shfl_xor(acc3[j], 8, 32);
                acc3[j] += __shfl_xor(acc3[j], 16, 32);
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
            uint32_t qr = exp_pairs[r_base + r];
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
extern "C" __global__ __launch_bounds__(256, 2) void smalltide_nemochonk_moe_w2_mxfp4_grouped(
    float* __restrict__ tmp,
    const _Float16* __restrict__ mid16,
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

// Bitmask-consuming W2 (`np <= 4`, `inter == 4096`): reads pre-built 512B bitmask from W1
// instead of redundantly scanning `mid16`.
// Grid: (n_launch_work, ceil(hidden / 64), 1), Block: 256.
extern "C" __global__ __launch_bounds__(256, 2) void smalltide_nemochonk_moe_w2_mxfp4_grouped_bm(
    float* __restrict__ tmp,
    const _Float16* __restrict__ mid16,
    const uint8_t* __restrict__ pool,
    const uint32_t* __restrict__ work,
    const uint32_t* __restrict__ pairs,
    const uint16_t* __restrict__ nz_bm16,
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
        const uint16_t* bm_wi = (nz_bm16 != nullptr && np <= 4u && inter == 4096u)
            ? (nz_bm16 + static_cast<size_t>(wi) * 256u)
            : nullptr;
        nc_moe_w2_neuron_major_sparse(tmp, mid16, slab, hdr, pairs + p0, np, hidden, inter, bm_wi);
        return;
    }
    nc_moe_mxfp4_body<false>(tmp, mid16, pool, work, pairs, slab_stride, inter, hidden, top_k);
}

// ---------------------------------------------------------------------------
// 5b. Prefill MoE `p32` WMMA (`rows >= 128`, cuts W1+W2 expert slab traffic 2x-4x)
// ---------------------------------------------------------------------------

// 32-pair prefill grouper + `z_in -> x16` cast.
// Grid: (1 + extra_f16_blocks, 1, 1), Block: 512.
extern "C" __global__ __launch_bounds__(512) void smalltide_nemochonk_moe_group_512_p32(
    uint32_t* __restrict__ desc,
    const uint32_t* __restrict__ route,
    const uint32_t* __restrict__ slot_table,
    _Float16* __restrict__ x16,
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
            nc_half4* dst4 = reinterpret_cast<nc_half4*>(x16);
            for (; i < n4; i += (gridDim.x - 1u) * 512u) {
                float4 fv = x4[i];
                nc_half4 h4 = {(_Float16)fv.x, (_Float16)fv.y, (_Float16)fv.z, (_Float16)fv.w};
                dst4[i] = h4;
            }
            return;
        }
    } else {
        uint32_t n4 = (rows * hidden) >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(z_in);
        nc_half4* dst4 = reinterpret_cast<nc_half4*>(x16);
        for (uint32_t i = tid; i < n4; i += 512u) {
            float4 fv = x4[i];
            nc_half4 h4 = {(_Float16)fv.x, (_Float16)fv.y, (_Float16)fv.z, (_Float16)fv.w};
            dst4[i] = h4;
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
    uint32_t nw = (c + 31u) >> 5;

    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t w_inc = nw, o_inc = c;
    #pragma unroll
    for (uint32_t d = 1u; d < 32u; d <<= 1u) {
        uint32_t wu = __shfl_up(w_inc, d, 32);
        uint32_t ou = __shfl_up(o_inc, d, 32);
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
            uint32_t wu = __shfl_up(w_sc, d, 32);
            uint32_t ou = __shfl_up(o_sc, d, 32);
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
        for (uint32_t p = 0u; p < c; p += 32u, ++wi) {
            if (wi < max_work) {
                work[wi * 4u + 0u] = slot;
                work[wi * 4u + 1u] = off + p;
                work[wi * 4u + 2u] = min(32u, c - p);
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
        if (e < 512u && s_slot[e] != 0xFFFFFFFFu) {
            uint32_t pos = atomicAdd(&s_cur[e], 1u);
            pairs[pos] = q;
        }
    }
}

// 32-pair Single-Read RDNA 4 WMMA MXFP4 W1 (`np <= 32`): decodes each W1 block ONCE across
// up to two 16-pair WMMA tiles (`c0, c1`), halving W1 VRAM bandwidth during prefill!
// Grid: (n_launch_work, ceil(inter / 64), 1), Block: 128 (4 Wave32 warps).
extern "C" __global__ __launch_bounds__(128, 4) void smalltide_nemochonk_moe_w1_mxfp4_p32(
    _Float16* __restrict__ mid16,
    const _Float16* __restrict__ x16,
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

    __shared__ uint32_t s_pairs[32];
    __shared__ uint32_t s_xrow[32];
    if (tid < np && tid < 32u) {
        uint32_t p = pairs[p0 + tid];
        s_pairs[tid] = p;
        s_xrow[tid] = p / top_k;
    }
    __syncthreads();

    uint32_t n0 = (blockIdx.y * 4u + wid) * 16u;
    if (n0 >= N) return;

    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint8_t* w_base = slab + hdr->w13_weight_offset;
    const uint8_t* s_base = slab + hdr->w13_scale_offset;
    size_t wrow = K >> 1;
    size_t srow = K >> 5;

    uint32_t nl = lane & 15u;
    uint32_t half_ = lane >> 4;
    uint32_t out_col = n0 + nl;
    bool b_ok = out_col < N;
    const uint8_t* w_row = w_base + static_cast<size_t>(b_ok ? out_col : 0u) * wrow;
    const uint8_t* s_row = s_base + static_cast<size_t>(b_ok ? out_col : 0u) * srow;

    bool a0_ok = nl < np;
    bool has_p1 = np > 16u;
    bool a1_ok = (16u + nl) < np;
    const _Float16* ar0 = x16 + static_cast<size_t>(a0_ok ? s_xrow[nl] : 0u) * K;
    const _Float16* ar1 = x16 + static_cast<size_t>(a1_ok ? s_xrow[16u + nl] : 0u) * K;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    st_float8 c0 = {};
    st_float8 c1 = {};
    uint32_t n_blk = K >> 5;
    for (uint32_t b = 0u; b < n_blk; ++b) {
        uint32_t k = b << 5;
        uint2 w = b_ok ? *reinterpret_cast<const uint2*>(w_row + (k >> 1) + half_ * 8u) : make_uint2(0u, 0u);
        float s = b_ok ? decode_ue8m0(s_row[b]) : 0.0f;
        st_half8 b0 = nc_e2m1x8_half8(w.x);
        st_half8 b1 = nc_e2m1x8_half8(w.y);

        const uint4* ap0 = reinterpret_cast<const uint4*>(ar0 + k + half_ * 16u);
        st_float8 t0 = {};
        t0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(as_half8(a0_ok ? ap0[0] : zero4), b0, t0);
        t0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(as_half8(a0_ok ? ap0[1] : zero4), b1, t0);
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) c0[i] = fmaf(t0[i], s, c0[i]);

        if (has_p1) {
            const uint4* ap1 = reinterpret_cast<const uint4*>(ar1 + k + half_ * 16u);
            st_float8 t1 = {};
            t1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(as_half8(a1_ok ? ap1[0] : zero4), b0, t1);
            t1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(as_half8(a1_ok ? ap1[1] : zero4), b1, t1);
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) c1[i] = fmaf(t1[i], s, c1[i]);
        }
    }

    if (!b_ok) return;
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        uint32_t mm0 = half_ * 8u + i;
        if (mm0 < np) {
            mid16[static_cast<size_t>(s_pairs[mm0]) * N + out_col] = (_Float16)nc_clamped_relu2(c0[i], 16.0f);
        }
        if (has_p1) {
            uint32_t mm1 = 16u + mm0;
            if (mm1 < np) {
                mid16[static_cast<size_t>(s_pairs[mm1]) * N + out_col] = (_Float16)nc_clamped_relu2(c1[i], 16.0f);
            }
        }
    }
}

// 32-pair Hybrid Prefill RDNA 4 WMMA W2 (`N_TILE = 128`, 8 Wave32 warps, 11.4 KB LDS):
// - `v1` neuron-major slabs with `np > 4`: 128-col WMMA with 32-neuron group zero-skipping (ZERO split-K!).
// - `v1` neuron-major slabs with `np <= 4`: 2x64 sparse neuron-major scalar.
// - `v0` row-major slabs: 2x64 `nc_moe_mxfp4_body` across pair halves `[0..16)` and `[16..32)`.
// Grid: (n_launch_work, ceil(hidden / 128), 1), Block: 256.
extern "C" __global__ __launch_bounds__(256, 2) void smalltide_nemochonk_moe_w2_mxfp4_p32(
    float* __restrict__ tmp,
    const _Float16* __restrict__ mid16,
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
    uint32_t p0 = work[wi * 4u + 1u];
    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);

    uint32_t tile_col0 = blockIdx.y * 128u;
    if (tile_col0 >= hidden) return;

    if (hdr->_reserved[0] == 1u) {
        if (np <= 4u) {
            nc_moe_w2_neuron_major_sparse(tmp, mid16, slab, hdr, pairs + p0, np, hidden, inter, nullptr, tile_col0);
            if (tile_col0 + 64u < hidden) {
                __syncthreads();
                nc_moe_w2_neuron_major_sparse(tmp, mid16, slab, hdr, pairs + p0, np, hidden, inter, nullptr, tile_col0 + 64u);
            }
            return;
        }

        uint32_t tid = threadIdx.x;
        uint32_t wid = tid >> 5;
        uint32_t lane = tid & 31u;
        uint32_t nl = lane & 15u;
        uint32_t half_ = lane >> 4;

        __shared__ uint32_t s_pairs[32];
        __shared__ _Float16 s_mid[32][40];   // 2,560 B
        __shared__ _Float16 s_w16[32][136];  // 8,704 B
        if (tid < np && tid < 32u) s_pairs[tid] = pairs[p0 + tid];
        __syncthreads();

        const uint8_t* w2_base = slab + hdr->w2_weight_offset;
        const uint8_t* s2_base = slab + hdr->w2_scale_offset;
        size_t w2_k_stride = static_cast<size_t>(hidden >> 1);
        size_t s2_g_stride = static_cast<size_t>(hidden);

        uint32_t warp_col = wid * 16u;
        uint32_t out_col = tile_col0 + warp_col + nl;
        bool col_ok = out_col < hidden;
        bool has_p1 = np > 16u;

        uint32_t p_loc = tid >> 2; // 0..31 (for tid < 128)
        uint32_t k8 = tid & 3u;    // 0..3 -> 8 halfs = uint4
        uint32_t k_loc = tid >> 3; // 0..31
        uint32_t c16 = (tid & 7u) * 16u; // 0, 16, .., 112 (8 bytes = uint2 -> 16 FP4 weights)
        bool c16_ok = (tile_col0 + c16) < hidden;
        size_t w2_c_off = static_cast<size_t>((tile_col0 + c16) >> 1);

        st_float8 c0 = {};
        st_float8 c1 = {};
        uint32_t n_blk = inter >> 5;
        for (uint32_t gb = 0u; gb < n_blk; ++gb) {
            uint32_t nz = 0u;
            if (tid < 128u) {
                if (p_loc < np) {
                    uint4 v = *reinterpret_cast<const uint4*>(
                        mid16 + static_cast<size_t>(s_pairs[p_loc]) * inter + (gb << 5) + k8 * 8u);
                    *reinterpret_cast<uint4*>(&s_mid[p_loc][k8 * 8u]) = v;
                    nz = (v.x | v.y | v.z | v.w) & 0x7FFF7FFFu;
                } else {
                    *reinterpret_cast<uint4*>(&s_mid[p_loc][k8 * 8u]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (!__syncthreads_or(nz != 0u)) continue;

            uint2 w16 = c16_ok
                ? *reinterpret_cast<const uint2*>(w2_base + static_cast<size_t>((gb << 5) + k_loc) * w2_k_stride + w2_c_off)
                : make_uint2(0u, 0u);
            float4 ev0, od0, ev1, od1;
            e2m1x8(w16.x, ev0, od0);
            e2m1x8(w16.y, ev1, od1);
            _Float16* wd = &s_w16[k_loc][c16];
            wd[0] = (_Float16)ev0.x; wd[1] = (_Float16)od0.x;
            wd[2] = (_Float16)ev0.y; wd[3] = (_Float16)od0.y;
            wd[4] = (_Float16)ev0.z; wd[5] = (_Float16)od0.z;
            wd[6] = (_Float16)ev0.w; wd[7] = (_Float16)od0.w;
            wd[8] = (_Float16)ev1.x; wd[9] = (_Float16)od1.x;
            wd[10] = (_Float16)ev1.y; wd[11] = (_Float16)od1.y;
            wd[12] = (_Float16)ev1.z; wd[13] = (_Float16)od1.z;
            wd[14] = (_Float16)ev1.w; wd[15] = (_Float16)od1.w;
            __syncthreads();

            if (col_ok) {
                float sc = decode_ue8m0(s2_base[static_cast<size_t>(gb) * s2_g_stride + out_col]);
                st_float8 t0 = {};
                st_float8 t1 = {};
                #pragma unroll
                for (uint32_t k0 = 0u; k0 < 32u; k0 += 16u) {
                    st_half8 bf;
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        bf[j] = s_w16[k0 + half_ * 8u + j][warp_col + nl];
                    }
                    st_half8 af0 = as_half8(*reinterpret_cast<const uint4*>(&s_mid[nl][k0 + half_ * 8u]));
                    t0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af0, bf, t0);
                    if (has_p1) {
                        st_half8 af1 = as_half8(*reinterpret_cast<const uint4*>(&s_mid[16u + nl][k0 + half_ * 8u]));
                        t1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af1, bf, t1);
                    }
                }
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    c0[i] = fmaf(t0[i], sc, c0[i]);
                    if (has_p1) c1[i] = fmaf(t1[i], sc, c1[i]);
                }
            }
            __syncthreads();
        }

        if (!col_ok) return;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            uint32_t mm0 = half_ * 8u + i;
            if (mm0 < np) {
                tmp[static_cast<size_t>(s_pairs[mm0]) * hidden + out_col] = c0[i];
            }
            if (has_p1) {
                uint32_t mm1 = 16u + mm0;
                if (mm1 < np) {
                    tmp[static_cast<size_t>(s_pairs[mm1]) * hidden + out_col] = c1[i];
                }
            }
        }
        return;
    }

    // v0 row-major slab fallback across 2x64 cols and pair halves [0..16), [16..32).
    for (uint32_t sc = 0u; sc < 2u; ++sc) {
        uint32_t c0 = tile_col0 + sc * 64u;
        if (c0 < hidden) {
            if (sc > 0u) __syncthreads();
            nc_moe_mxfp4_body<false>(tmp, mid16, pool, work, pairs, slab_stride, inter, hidden, top_k, nullptr, 0.0f, 0u, c0);
            if (np > 16u) {
                __syncthreads();
                nc_moe_mxfp4_body<false>(tmp, mid16, pool, work, pairs, slab_stride, inter, hidden, top_k, nullptr, 0.0f, 16u, c0);
            }
        }
    }
}

// Grid: (rows, 1, 1), Block: 256.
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
            wreg[c] = (i < h4) ? pw[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    {
        const uint32_t* ids = route + static_cast<size_t>(r) * (2u * top_k);
        const float* wts = reinterpret_cast<const float*>(ids + top_k);
        if (renorm_slot_table == nullptr) {
            if (tid < top_k) {
                s_ew[tid] = wts[tid];
            }
        } else if (tid < 32u) {
            float wk = (tid < top_k) ? wts[tid] : 0.0f;
            bool alive = (tid < top_k) && (renorm_slot_table[ids[tid]] != 0xFFFFFFFFu);
            float tot = wave32_sum(wk);
            float ex = wave32_sum(alive ? wk : 0.0f);
            if (tid < top_k) {
                float renorm = (ex > 1e-12f) ? (tot / ex) : 0.0f;
                s_ew[tid] = alive ? (wk * renorm) : 0.0f;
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
                        float4 v = t4[static_cast<size_t>(k) * h4 + i];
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
                float4 v = x4[i];
                vreg[k] = v;
                sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
            }
        }
        float inv = rsqrtf(nc_block256_sum(sq, s_w) / static_cast<float>(hidden) + eps);
        #pragma unroll
        for (uint32_t k = 0u; k < 3u; ++k) {
            uint32_t i = tid + k * 256u;
            if (i < h4) {
                float4 wv = w4[i], v = vreg[k];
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
// 7. Zero-Sync GPU MTP Draft & Verify Helpers (RDNA 4 Wave32)
// ---------------------------------------------------------------------------

// Zero-copy BF16 embedding gather driven directly by GPU token IDs (0 CPU sync).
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
// Grid: (1, 1, 1), Block: 256 (8 Wave32 warps).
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

    __shared__ float s_val[256];
    __shared__ uint32_t s_idx[256];
    __shared__ float s_cdf[256];
    __shared__ float s_w[8];
    __shared__ uint32_t s_wi[8];

    uint32_t cnt = in_cnt[0];
    if (cnt == 0u || cnt > cap || cap > 256u) {
        float best_v = -3.4028234e38f;
        uint32_t best_i = 0u;
        for (uint32_t i = tid; i < vocab; i += 256u) {
            float v = logits_fallback[i];
            if (v > best_v) {
                best_v = v;
                best_i = i;
            }
        }
        #pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) {
            float ov = __shfl_xor(best_v, off, 32);
            uint32_t oi = __shfl_xor(best_i, off, 32);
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

    float bv = my_v;
    uint32_t bi = my_i;
    #pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        float ov = __shfl_xor(bv, off, 32);
        uint32_t oi = __shfl_xor(bi, off, 32);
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
        float u = __shfl_up(cdf_w, d, 32);
        if (lane >= d) cdf_w += u;
    }
    if (lane == 31u) s_w[wid] = cdf_w;
    __syncthreads();
    if (wid == 0u) {
        float wv = (lane < 8u) ? s_w[lane] : 0.0f;
        float sc = wv;
        #pragma unroll
        for (uint32_t d = 1u; d < 8u; d <<= 1u) {
            float u = __shfl_up(sc, d, 32);
            if (lane >= d) sc += u;
        }
        if (lane < 8u) s_w[lane] = sc - wv;
    }
    __syncthreads();
    float cdf = cdf_w + s_w[wid];
    s_cdf[tid] = cdf;

    uint32_t w_act = static_cast<uint32_t>(__popc(static_cast<uint32_t>(__ballot(active))));
    uint32_t my_cut = (active && top_p < 1.0f && cdf >= top_p) ? (tid + 1u) : 257u;
    #pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        my_cut = min(my_cut, __shfl_xor(my_cut, off, 32));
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
        my_pick = min(my_pick, __shfl_xor(my_pick, off, 32));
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

// ---------------------------------------------------------------------------
// 8. Wave 6: Fused FP8 Decode Clamped-ReLU^2 + Active-Neuron Sparse W2 + NT WMMA
// ---------------------------------------------------------------------------

// Split-K RDNA 4 FP8 WMMA decode W1 + Clamped ReLU^2 + optional active-neuron index (`nz_meta`),
// cooperative `zero_y` zeroing (for Split-K sparse W2 atomicAdd), and `next_nz_meta[0] = 0` reset.
// Supports `1 <= m_rows <= 8`, `k_cols % 32 == 0`, `n_rows % 16 == 0`.
// Grid: (ceil(n_rows / 16), 1, 1), Block: `kw * 32` (`kw = min(8, max(1, k_cols / 32))`).
extern "C" __global__ __launch_bounds__(256, 4) void smalltide_nemochonk_fp8_w1_relu2_idx(
    float* __restrict__ y,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scales,
    uint32_t* __restrict__ nz_meta,
    uint32_t* __restrict__ next_nz_meta,
    float* __restrict__ zero_y,
    uint32_t zero_elems,
    uint32_t m_rows,
    uint32_t n_rows,
    uint32_t k_cols,
    float clamp_scale,
    float sparse_eps
) {
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t kw = blockDim.x >> 5;

    if (next_nz_meta != nullptr && blockIdx.x == 0u && tid == 0u) {
        next_nz_meta[0] = 0u;
    }
    if (zero_y != nullptr) {
        uint32_t z4 = zero_elems >> 2;
        uint32_t gtid = blockIdx.x * blockDim.x + tid;
        uint32_t gstride = gridDim.x * blockDim.x;
        float4* zy4 = reinterpret_cast<float4*>(zero_y);
        for (uint32_t i = gtid; i < z4; i += gstride) {
            zy4[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        uint32_t tail0 = z4 << 2;
        if (tail0 + gtid < zero_elems) {
            zero_y[tail0 + gtid] = 0.0f;
        }
    }

    uint32_t n0 = blockIdx.x * 16u;
    if (n0 >= n_rows) return;

    uint32_t nl = lane & 15u;
    uint32_t half_ = lane >> 4;
    uint32_t out_row = n0 + nl;
    bool b_ok = out_row < n_rows;
    bool a_ok = nl < m_rows;
    const uint8_t* wr = w_fp8 + static_cast<size_t>(b_ok ? out_row : 0u) * k_cols;
    const float* xr = x + static_cast<size_t>(a_ok ? nl : 0u) * k_cols;
    uint32_t hoff = half_ * 16u;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    st_float8 c = {};
    uint32_t k_step = kw * 32u;
    for (uint32_t k = wid * 32u; k < k_cols; k += k_step) {
        uint32_t base = k + hoff;
        uint4 wv = b_ok ? *reinterpret_cast<const uint4*>(wr + base) : zero4;
        const float4* xp = reinterpret_cast<const float4*>(xr + base);
        float4 x0 = a_ok ? xp[0] : make_float4(0, 0, 0, 0);
        float4 x1 = a_ok ? xp[1] : make_float4(0, 0, 0, 0);
        float4 x2 = a_ok ? xp[2] : make_float4(0, 0, 0, 0);
        float4 x3 = a_ok ? xp[3] : make_float4(0, 0, 0, 0);
        st_half8 a0, a1;
        a0[0] = (_Float16)x0.x; a0[1] = (_Float16)x0.y; a0[2] = (_Float16)x0.z; a0[3] = (_Float16)x0.w;
        a0[4] = (_Float16)x1.x; a0[5] = (_Float16)x1.y; a0[6] = (_Float16)x1.z; a0[7] = (_Float16)x1.w;
        a1[0] = (_Float16)x2.x; a1[1] = (_Float16)x2.y; a1[2] = (_Float16)x2.z; a1[3] = (_Float16)x2.w;
        a1[4] = (_Float16)x3.x; a1[5] = (_Float16)x3.y; a1[6] = (_Float16)x3.z; a1[7] = (_Float16)x3.w;
        c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, fp8x8_to_half8(make_uint2(wv.x, wv.y)), c);
        c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, fp8x8_to_half8(make_uint2(wv.z, wv.w)), c);
    }

    // For `m_rows <= 8`, all active output rows `0..m_rows-1` reside in `half_ == 0u` (`lane < 16`)!
    if (kw > 1u) {
        __shared__ float s_red[8][16][8];
        if (wid > 0u && half_ == 0u) {
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                if (i < m_rows) s_red[wid][nl][i] = c[i];
            }
        }
        __syncthreads();
        if (wid != 0u) return;
        if (half_ == 0u) {
            for (uint32_t w = 1u; w < kw; ++w) {
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    if (i < m_rows) c[i] += s_red[w][nl][i];
                }
            }
        }
    }

    bool any_act = false;
    if (half_ == 0u && b_ok) {
        float sc = (row_scales != nullptr) ? row_scales[out_row] : 1.0f;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            if (i < m_rows) {
                float v = nc_clamped_relu2(c[i] * sc, clamp_scale);
                if (v <= sparse_eps) {
                    v = 0.0f;
                } else {
                    any_act = true;
                }
                y[static_cast<size_t>(i) * n_rows + out_row] = v;
            }
        }
    }

    if (nz_meta != nullptr) {
        uint32_t mask = static_cast<uint32_t>(__ballot(half_ == 0u && b_ok && any_act));
        uint32_t tot = static_cast<uint32_t>(__popc(mask));
        if (tot > 0u) {
            uint32_t base = 0u;
            if (lane == 0u) base = atomicAdd(nz_meta, tot);
            base = __shfl(base, 0, 32);
            if (half_ == 0u && b_ok && any_act) {
                uint32_t pos = static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
                nz_meta[1u + base + pos] = out_row;
            }
        }
    }
}

// Neuron-major sparse FP8 W2 decode kernel (`W_T[k_cols, n_rows]`, `1 <= m_rows <= MAX_R`):
// Consumes `nz_meta` (`nz_meta[0] = nnz`, `nz_meta[1..1+nnz]`), skipping ~85% zero neurons!
// Grid: (ceil(n_rows / N_TILE), split_k, 1), Block: 256 (8 Wave32 warps).
template <uint32_t MAX_R, bool WIDE8>
__device__ __forceinline__ void nc_fp8_w2_sparse_body(
    float* __restrict__ y,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_t,
    const float* __restrict__ row_scales,
    const uint32_t* __restrict__ nz_meta,
    uint32_t m_rows,
    uint32_t n_rows,
    uint32_t k_cols
) {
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
        const uint8_t* ptr = w_t + static_cast<size_t>(k_idx) * n_rows + col0;
        if constexpr (WIDE8) {
            return *reinterpret_cast<const uint2*>(ptr);
        } else {
            return make_uint2(*reinterpret_cast<const uint32_t*>(ptr), 0u);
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
        uint32_t k0 = nz_meta[1u + idx0];
        uint32_t idx1 = idx0 + stride;
        uint32_t k1 = (idx1 < nnz) ? nz_meta[1u + idx1] : 0u;
        uint2 w_cur = ld_w(k0);
        for (uint32_t idx = idx0; idx < nnz; idx += stride) {
            uint32_t idx_n1 = idx + stride;
            uint32_t idx_n2 = idx + 2u * stride;
            uint2 w_nxt = (idx_n1 < nnz) ? ld_w(k1) : make_uint2(0u, 0u);
            uint32_t k2 = (idx_n2 < nnz) ? nz_meta[1u + idx_n2] : 0u;

            float4 wf0 = decode_fp8x4(w_cur.x);
            float4 wf1 = WIDE8 ? decode_fp8x4(w_cur.y) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (uint32_t r = 0u; r < MAX_R; ++r) {
                if (r < m_rows) {
                    float xr = x[static_cast<size_t>(r) * k_cols + k0];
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
        ? *reinterpret_cast<const float4*>(row_scales + col0)
        : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    float4 sc1 = (WIDE8 && col_ok && row_scales != nullptr)
        ? *reinterpret_cast<const float4*>(row_scales + col0 + 4u)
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

    #pragma unroll
    for (uint32_t r = 0u; r < MAX_R; ++r) {
        if (r < m_rows) {
            flush4(r, 0u, acc[r][0], acc[r][1], acc[r][2], acc[r][3], sc0);
            if constexpr (WIDE8) {
                flush4(r, 4u, acc[r][4], acc[r][5], acc[r][6], acc[r][7], sc1);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void smalltide_nemochonk_fp8_w2_sparse_r1(
    float* __restrict__ y, const float* __restrict__ x, const uint8_t* __restrict__ w_t,
    const float* __restrict__ row_scales, const uint32_t* __restrict__ nz_meta,
    uint32_t m_rows, uint32_t n_rows, uint32_t k_cols
) {
    nc_fp8_w2_sparse_body<1u, true>(y, x, w_t, row_scales, nz_meta, m_rows, n_rows, k_cols);
}

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_nemochonk_fp8_w2_sparse_r4(
    float* __restrict__ y, const float* __restrict__ x, const uint8_t* __restrict__ w_t,
    const float* __restrict__ row_scales, const uint32_t* __restrict__ nz_meta,
    uint32_t m_rows, uint32_t n_rows, uint32_t k_cols
) {
    nc_fp8_w2_sparse_body<4u, true>(y, x, w_t, row_scales, nz_meta, m_rows, n_rows, k_cols);
}

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_nemochonk_fp8_w2_sparse_r8(
    float* __restrict__ y, const float* __restrict__ x, const uint8_t* __restrict__ w_t,
    const float* __restrict__ row_scales, const uint32_t* __restrict__ nz_meta,
    uint32_t m_rows, uint32_t n_rows, uint32_t k_cols
) {
    nc_fp8_w2_sparse_body<8u, false>(y, x, w_t, row_scales, nz_meta, m_rows, n_rows, k_cols);
}

// Neuron-major (`W_T[k_cols, n_rows]`) RDNA 4 FP8 prefill WMMA GEMM (`x16` pre-converted to f16).
// 64 M-rows x 64 N-cols x 32 K-tile, 4 Wave32 warps (2x2), 9.2 KB LDS, coalesced 64B W_T loads!
// Grid: (ceil(n_rows / 64), ceil(m_rows / 64), 1), Block: 128. Requires `k_cols % 32 == 0, n_rows % 16 == 0`.
extern "C" __global__ __launch_bounds__(128, 2) void smalltide_nemochonk_fp8_nt_rows_wmma(
    float* __restrict__ y,
    const _Float16* __restrict__ x16,
    const uint8_t* __restrict__ w_t,
    const float* __restrict__ row_scales,
    uint32_t m_rows,
    uint32_t n_rows,
    uint32_t k_cols
) {
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t nl = lane & 15u;
    uint32_t half_ = lane >> 4;
    uint32_t wm = wid >> 1; // 0..1 -> 32 M-rows
    uint32_t wn = wid & 1u; // 0..1 -> 32 N-cols

    uint32_t m0 = blockIdx.y * 64u;
    uint32_t n0 = blockIdx.x * 64u;
    if (m0 >= m_rows || n0 >= n_rows) return;

    __shared__ _Float16 s_x[64][36]; // 4,608 B
    __shared__ _Float16 s_w[32][72]; // 4,608 B

    st_float8 c[2][2];
    #pragma unroll
    for (uint32_t mi = 0u; mi < 2u; ++mi) {
        #pragma unroll
        for (uint32_t ni = 0u; ni < 2u; ++ni) c[mi][ni] = (st_float8){};
    }

    uint32_t wk = tid >> 2;          // 0..31
    uint32_t wc16 = (tid & 3u) * 16u; // 0, 16, 32, 48
    bool w_ok = (n0 + wc16) < n_rows;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    for (uint32_t k = 0u; k < k_cols; k += 32u) {
        #pragma unroll
        for (uint32_t u = 0u; u < 2u; ++u) {
            uint32_t idx = u * 128u + tid;
            uint32_t xm = idx >> 2;
            uint32_t xk8 = (idx & 3u) * 8u;
            uint4 xv = (m0 + xm < m_rows)
                ? *reinterpret_cast<const uint4*>(x16 + static_cast<size_t>(m0 + xm) * k_cols + k + xk8)
                : zero4;
            *reinterpret_cast<uint4*>(&s_x[xm][xk8]) = xv;
        }
        uint4 wv = w_ok
            ? *reinterpret_cast<const uint4*>(w_t + static_cast<size_t>(k + wk) * n_rows + n0 + wc16)
            : zero4;
        float4 d0 = decode_fp8x4(wv.x);
        float4 d1 = decode_fp8x4(wv.y);
        float4 d2 = decode_fp8x4(wv.z);
        float4 d3 = decode_fp8x4(wv.w);
        _Float16* wd = &s_w[wk][wc16];
        wd[0] = (_Float16)d0.x; wd[1] = (_Float16)d0.y; wd[2] = (_Float16)d0.z; wd[3] = (_Float16)d0.w;
        wd[4] = (_Float16)d1.x; wd[5] = (_Float16)d1.y; wd[6] = (_Float16)d1.z; wd[7] = (_Float16)d1.w;
        wd[8] = (_Float16)d2.x; wd[9] = (_Float16)d2.y; wd[10] = (_Float16)d2.z; wd[11] = (_Float16)d2.w;
        wd[12] = (_Float16)d3.x; wd[13] = (_Float16)d3.y; wd[14] = (_Float16)d3.z; wd[15] = (_Float16)d3.w;
        __syncthreads();

        #pragma unroll
        for (uint32_t dk = 0u; dk < 32u; dk += 16u) {
            st_half8 af0 = as_half8(*reinterpret_cast<const uint4*>(&s_x[wm * 32u + nl][dk + half_ * 8u]));
            st_half8 af1 = as_half8(*reinterpret_cast<const uint4*>(&s_x[wm * 32u + 16u + nl][dk + half_ * 8u]));
            #pragma unroll
            for (uint32_t ni = 0u; ni < 2u; ++ni) {
                st_half8 bf;
                uint32_t col = wn * 32u + ni * 16u + nl;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    bf[j] = s_w[dk + half_ * 8u + j][col];
                }
                c[0][ni] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af0, bf, c[0][ni]);
                c[1][ni] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af1, bf, c[1][ni]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t ni = 0u; ni < 2u; ++ni) {
        uint32_t n = n0 + wn * 32u + ni * 16u + nl;
        if (n >= n_rows) continue;
        float sc = (row_scales != nullptr) ? row_scales[n] : 1.0f;
        #pragma unroll
        for (uint32_t mi = 0u; mi < 2u; ++mi) {
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                uint32_t mm = m0 + wm * 32u + mi * 16u + half_ * 8u + i;
                if (mm < m_rows) {
                    y[static_cast<size_t>(mm) * n_rows + n] = c[mi][ni][i] * sc;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Wave 10L-2 lm_head Q4 block-64 certified sidecar (HIP port of the CUDA
// `smalltide_lmhead_q4_*` family in `nemochonk_ops.cuh`).
//
// The sidecar *format* and the scratch layout in `best_lb_buf` are intentionally the
// same as CUDA's, so `LmHeadQ4Cert` (model crate) is backend-agnostic:
//   q4_w [n_rows, k_cols/2]        unsigned 4-bit codes, per 128-elem pair:
//                                  bytes [0..32) even block-64, [32..64) odd, permuted
//                                  by 16-elem slices (see the pack kernel below).
//   q4_meta [n_rows, k_cols/64]    packed (half zero_rd, half scale_ru) per block-64.
//   q4_row_norms [n_rows] float2   (||w-w_hat||_2, ||w_hat||_2), inflated by 1.002.
//   best_lb_buf (u32 words)        [0..16) u64 best packed, [32..) float2 x norms,
//                                  [64..80) float z_best_exact, [80..96) top1 ids /
//                                  done_cnt, [96..) x_bf16 block sums, [4160..) x_bf16.
//
// What differs from CUDA is only the execution strategy: RDNA4 has no PDL and no
// `mma.sync` BF16 path in this file, so the screener is a wave32 scalar kernel (one
// warp per vocab row; the Q4 weights are read once and applied to every activation
// row). The *certificate* is unchanged: upper bound = q4_dot + Cauchy-Schwarz
// residual bound, then exact FP8 rescore of the survivors -- the emitted logits are
// therefore exact FP8 logits (Numerical class A), not approximations.
// ---------------------------------------------------------------------------

__device__ __forceinline__ float nc_wave32_min(float v) {
    v = fminf(v, __shfl_xor(v, 16, 32));
    v = fminf(v, __shfl_xor(v, 8, 32));
    v = fminf(v, __shfl_xor(v, 4, 32));
    v = fminf(v, __shfl_xor(v, 2, 32));
    v = fminf(v, __shfl_xor(v, 1, 32));
    return v;
}

__device__ __forceinline__ uint16_t nc_f16_bits_rn(float f) {
    _Float16 h = (_Float16)f;
    uint16_t u;
    __builtin_memcpy(&u, &h, sizeof(u));
    return u;
}

__device__ __forceinline__ float nc_f16_bits_float(uint16_t u) {
    _Float16 h;
    __builtin_memcpy(&h, &u, sizeof(h));
    return static_cast<float>(h);
}

// Steps a finite half one ULP in the ordered (sign-magnitude) direction, saturating
// at +-inf. Used to turn round-to-nearest into directed rounding for the certificate.
__device__ __forceinline__ uint16_t nc_f16_step_ordered(uint16_t u, int step) {
    int key = (u & 0x8000u) ? -static_cast<int>(u & 0x7FFFu) : static_cast<int>(u & 0x7FFFu);
    key += step;
    if (key > 0x7C00) key = 0x7C00;
    if (key < -0x7C00) key = -0x7C00;
    if (key >= 0) return static_cast<uint16_t>(key);
    return static_cast<uint16_t>(0x8000u | static_cast<uint16_t>(-key));
}

__device__ __forceinline__ uint16_t nc_f32_to_f16_rd_bits(float f) {
    uint16_t u = nc_f16_bits_rn(f);
    if (isfinite(f) && nc_f16_bits_float(u) > f) u = nc_f16_step_ordered(u, -1);
    return u;
}

__device__ __forceinline__ uint16_t nc_f32_to_f16_ru_bits(float f) {
    uint16_t u = nc_f16_bits_rn(f);
    if (isfinite(f) && nc_f16_bits_float(u) < f) u = nc_f16_step_ordered(u, +1);
    return u;
}

__device__ __forceinline__ float nc_bf16_elem(uint2 v, uint32_t idx) {
    uint32_t w = (idx < 2u) ? v.x : v.y;
    uint16_t b = static_cast<uint16_t>((w >> ((idx & 1u) * 16u)) & 0xFFFFu);
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

// Packs FP8 E4M3FN `lm_head [n_rows, k_cols]` + `row_scale[n_rows]` into the unsigned
// 4-bit block-64 sidecar. Grid: (ceil(n_rows/8),1,1), Block: 256 (one warp per row).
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
    uint32_t tid = lane >> 3;
    uint32_t sub = lane & 7u;

    float sc = (row_scale != nullptr) ? row_scale[v] : 1.0f;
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
        bool any_nf = (__ballot(nf) != 0u);

        float w_min = nc_wave32_min(fminf(w0, w1));
        float w_max = nc_wave32_max(fmaxf(w0, w1));

        uint8_t packed1 = 0u;
        uint16_t zero_bits = 0x7C00u;
        uint16_t scale_bits = 0x7C00u;
        bool block_ok = false;

        if (!any_nf) {
            zero_bits = nc_f32_to_f16_rd_bits(w_min);
            float zero_f = nc_f16_bits_float(zero_bits);
            if (isfinite(zero_f)) {
                float span = w_max - zero_f;
                if (span <= 0.0f) {
                    scale_bits = 0u;
                    packed1 = 0u;
                    float e0 = w0 - zero_f;
                    float e1 = w1 - zero_f;
                    e2_acc = fmaf(e0, e0, fmaf(e1, e1, e2_acc));
                    w2_acc = fmaf(zero_f, zero_f, fmaf(zero_f, zero_f, w2_acc));
                    block_ok = true;
                } else {
                    float scale_raw = span / 15.0f;
                    scale_bits = nc_f32_to_f16_ru_bits(scale_raw);
                    float scale_f = nc_f16_bits_float(scale_bits);
                    if (isfinite(scale_f) && scale_f > 0.0f) {
                        auto quant = [&](float w) -> uint32_t {
                            int q = static_cast<int>(rintf((w - zero_f) / scale_f));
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
                        scale_bits = 0x7C00u;
                    }
                }
            }
        }
        if (!block_ok) row_nf = true;
        dst_pair_base[(tid << 4) + byte_off_in_tid + sub] = packed1;
        if (lane == 0u) {
            m_row[b] = static_cast<uint32_t>(zero_bits) | (static_cast<uint32_t>(scale_bits) << 16);
        }
    };

    for (uint32_t p = 0u; p < n_pairs; ++p) {
        uint8_t* dst_pair = q_row + (p << 6);
        pack_block64(p << 1, dst_pair, 0u);
        pack_block64((p << 1) + 1u, dst_pair, 8u);
    }

    float e2_sum = wave32_sum(e2_acc);
    float w2_sum = wave32_sum(w2_acc);
    bool any_row_nf = (__ballot(row_nf) != 0u);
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

// Initializes the packed best/count slots, pre-converts x to BF16 and computes the
// per-block-64 sums and per-row L2 norms. Grid: (1, m_rows, 1), Block: 256.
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
    uint32_t n_pairs = k_cols >> 7;

    if (threadIdx.x == 0u) {
        reinterpret_cast<unsigned long long*>(best_lb_buf)[r] = 0ULL;
        cand_count[r] = 0u;
        if (r == 0u) best_lb_buf[80u] = 0u;
    }

    const float4* xv_row = reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * k_cols);
    uint2* xb_row = reinterpret_cast<uint2*>(best_lb_buf + 4160u) + static_cast<size_t>(r) * (k_cols >> 2);
    float* xsum_row = reinterpret_cast<float*>(best_lb_buf + 96u) + static_cast<size_t>(r) * (k_cols >> 6);

    float x2_acc = 0.0f;
    float xe2_acc = 0.0f;

    for (uint32_t p = warp; p < n_pairs; p += 8u) {
        uint32_t base4 = p << 5;
        float4 xf = xv_row[base4 + lane];
        uint32_t b01 = nc_pack_bf16x2_rne(xf.x, xf.y);
        uint32_t b23 = nc_pack_bf16x2_rne(xf.z, xf.w);
        xb_row[base4 + lane] = make_uint2(b01, b23);

        float2 f01 = make_float2(__uint_as_float((b01 & 0xFFFFu) << 16), __uint_as_float(b01 & 0xFFFF0000u));
        float2 f23 = make_float2(__uint_as_float((b23 & 0xFFFFu) << 16), __uint_as_float(b23 & 0xFFFF0000u));
        float bs = (f01.x + f01.y) + (f23.x + f23.y);
        bs += __shfl_xor(bs, 8, 32);
        bs += __shfl_xor(bs, 4, 32);
        bs += __shfl_xor(bs, 2, 32);
        bs += __shfl_xor(bs, 1, 32);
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

// Wave32 scalar screener: one warp per vocab row, Q4 weights read once and applied
// to every activation row. `WRITE_UB` also writes the certified upper bounds into
// `cert_ub` (the logits buffer); otherwise it only tracks the approximate argmax.
template <uint32_t MAXR, bool WRITE_UB>
__device__ __forceinline__ void nc_lmhead_q4_screen_body(
    float* __restrict__ cert_ub,
    uint32_t* __restrict__ best_lb_buf,
    const uint8_t* __restrict__ q4_w,
    const uint32_t* __restrict__ q4_meta,
    const float2* __restrict__ q4_row_norms,
    uint32_t m_rows,
    uint32_t n_rows,
    uint32_t k_cols
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t v = blockIdx.x * (blockDim.x >> 5) + warp;
    bool blo = v < n_rows;
    uint32_t vv = blo ? v : 0u;

    uint32_t n_blocks64 = k_cols >> 6;
    uint32_t n_pairs = k_cols >> 7;
    uint32_t k_half = k_cols >> 1;
    uint32_t xb_stride = k_cols >> 2;

    const uint8_t* q_row = q4_w + static_cast<size_t>(vv) * k_half;
    const uint32_t* m_row = q4_meta + static_cast<size_t>(vv) * n_blocks64;
    const uint2* xb_all = reinterpret_cast<const uint2*>(best_lb_buf + 4160u);
    const float* xsum_all = reinterpret_cast<const float*>(best_lb_buf + 96u);

    uint32_t byte_even = ((lane >> 3) << 4) + (lane & 7u);
    // Pack layout interleaves the two block-64s per 16-elem slice: within each
    // tid's 16-byte chunk, bytes [0..8) are the even block and [8..16) the odd one.
    uint32_t byte_odd = byte_even + 8u;
    uint32_t pair_x = lane >> 1;
    uint32_t xoff = (lane & 1u) * 2u;

    float d[16] = {};
    bool nf = false;

    for (uint32_t p = 0u; p < n_pairs; ++p) {
        uint8_t qe = blo ? q_row[(p << 6) + byte_even] : 0u;
        uint8_t qo = blo ? q_row[(p << 6) + byte_odd] : 0u;
        uint2 meta = blo ? *reinterpret_cast<const uint2*>(m_row + p) : make_uint2(0u, 0u);

        float z0e = nc_f16_bits_float(static_cast<uint16_t>(meta.x & 0xFFFFu));
        float s0e = nc_f16_bits_float(static_cast<uint16_t>(meta.x >> 16));
        float z0o = nc_f16_bits_float(static_cast<uint16_t>(meta.y & 0xFFFFu));
        float s0o = nc_f16_bits_float(static_cast<uint16_t>(meta.y >> 16));
        if (blo && (!isfinite(z0e) || !isfinite(s0e) || !isfinite(z0o) || !isfinite(s0o))) nf = true;

        float qe0 = static_cast<float>(qe & 0xFu);
        float qe1 = static_cast<float>((qe >> 4) & 0xFu);
        float qo0 = static_cast<float>(qo & 0xFu);
        float qo1 = static_cast<float>((qo >> 4) & 0xFu);

        #pragma unroll
        for (uint32_t r = 0u; r < MAXR; ++r) {
            if (r >= m_rows) break;
            const uint2* xb = xb_all + static_cast<size_t>(r) * xb_stride + (p << 5);
            float xe0 = nc_bf16_elem(xb[pair_x], xoff);
            float xe1 = nc_bf16_elem(xb[pair_x], xoff + 1u);
            float xo0 = nc_bf16_elem(xb[16u + pair_x], xoff);
            float xo1 = nc_bf16_elem(xb[16u + pair_x], xoff + 1u);
            const float* xs = xsum_all + static_cast<size_t>(r) * n_blocks64 + (p << 1);
            float acc = d[r];
            acc = fmaf(s0e, fmaf(qe0, xe0, qe1 * xe1), acc);
            acc = fmaf(s0o, fmaf(qo0, xo0, qo1 * xo1), acc);
            // The zero * block-sum term is a whole-block contribution: add it on lane 0
            // only, otherwise the final wave32 reduction would count it 32 times.
            if (lane == 0u) {
                acc = fmaf(z0e, xs[0], acc);
                acc = fmaf(z0o, xs[1], acc);
            }
            d[r] = acc;
        }
    }

    bool any_nf = blo && (__ballot(nf) != 0u);
    unsigned long long* best_packed = reinterpret_cast<unsigned long long*>(best_lb_buf);
    const float2* row_x_norms = reinterpret_cast<const float2*>(best_lb_buf + 32u);
    float2 rn = (blo && WRITE_UB && q4_row_norms != nullptr) ? q4_row_norms[v] : make_float2(INFINITY, INFINITY);

    #pragma unroll
    for (uint32_t r = 0u; r < MAXR; ++r) {
        if (r >= m_rows) break;
        float q = wave32_sum(d[r]);
        if (lane == 0u && blo) {
            if (!any_nf && isfinite(q)) {
                if constexpr (WRITE_UB) {
                    float2 xn = row_x_norms[r];
                    float err = fmaf(rn.x, xn.x, fmaf(rn.y, xn.y, fmaf(1.0e-5f * rn.y, xn.x, 1.0e-4f)));
                    float ub = q + err;
                    cert_ub[static_cast<size_t>(r) * n_rows + v] = isfinite(ub) ? ub : INFINITY;
                }
                unsigned long long pk = (static_cast<unsigned long long>(nc_float_to_asc_u32(q)) << 32)
                                      | static_cast<unsigned long long>(v);
                atomicMax(&best_packed[r], pk);
            } else if constexpr (WRITE_UB) {
                cert_ub[static_cast<size_t>(r) * n_rows + v] = INFINITY;
            }
        }
    }
}

extern "C" __global__ void smalltide_lmhead_q4_screen_r1(
    float* __restrict__ cert_ub, uint32_t* __restrict__ best_lb_bits,
    const uint8_t* __restrict__ q4_w, const uint32_t* __restrict__ q4_meta,
    const float2* __restrict__ q4_row_norms, uint32_t m_rows, uint32_t n_rows, uint32_t k_cols
) {
    nc_lmhead_q4_screen_body<1u, true>(cert_ub, best_lb_bits, q4_w, q4_meta, q4_row_norms, m_rows, n_rows, k_cols);
}

extern "C" __global__ void smalltide_lmhead_q4_screen_r4(
    float* __restrict__ cert_ub, uint32_t* __restrict__ best_lb_bits,
    const uint8_t* __restrict__ q4_w, const uint32_t* __restrict__ q4_meta,
    const float2* __restrict__ q4_row_norms, uint32_t m_rows, uint32_t n_rows, uint32_t k_cols
) {
    nc_lmhead_q4_screen_body<4u, true>(cert_ub, best_lb_bits, q4_w, q4_meta, q4_row_norms, m_rows, n_rows, k_cols);
}

extern "C" __global__ void smalltide_lmhead_q4_screen_r8(
    float* __restrict__ cert_ub, uint32_t* __restrict__ best_lb_bits,
    const uint8_t* __restrict__ q4_w, const uint32_t* __restrict__ q4_meta,
    const float2* __restrict__ q4_row_norms, uint32_t m_rows, uint32_t n_rows, uint32_t k_cols
) {
    nc_lmhead_q4_screen_body<8u, true>(cert_ub, best_lb_bits, q4_w, q4_meta, q4_row_norms, m_rows, n_rows, k_cols);
}

extern "C" __global__ void smalltide_lmhead_q4_screen_r16(
    float* __restrict__ cert_ub, uint32_t* __restrict__ best_lb_bits,
    const uint8_t* __restrict__ q4_w, const uint32_t* __restrict__ q4_meta,
    const float2* __restrict__ q4_row_norms, uint32_t m_rows, uint32_t n_rows, uint32_t k_cols
) {
    nc_lmhead_q4_screen_body<16u, true>(cert_ub, best_lb_bits, q4_w, q4_meta, q4_row_norms, m_rows, n_rows, k_cols);
}

// Exact FP8 rescore of the single approximate winner per activation row.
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
        uint4 w16 = w_vec[c];
        uint32_t base4 = c << 2;
        float4 x0 = x_vec[base4 + 0u];
        float4 x1 = x_vec[base4 + 1u];
        float4 x2 = x_vec[base4 + 2u];
        float4 x3 = x_vec[base4 + 3u];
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
            float sc = (row_scale != nullptr) ? row_scale[v] : 1.0f;
            float z_exact = val * sc;
            float eps = fmaxf(1.0e-4f, fabsf(z_exact) * 1.0e-5f);
            reinterpret_cast<float*>(best_lb_buf + 64u)[r] = z_exact - eps;
            best_lb_buf[80u + r] = v;
        }
    }
}

// Approximate draft argmax from the Q4 sidecar (no UB write, no rescore).
extern "C" __global__ void smalltide_lmhead_q4_draft_argmax(
    uint32_t* __restrict__ out_ids,
    uint32_t* __restrict__ best_lb_buf,
    const uint8_t* __restrict__ q4_w,
    const uint32_t* __restrict__ q4_meta,
    uint32_t m_rows,
    uint32_t n_rows,
    uint32_t k_cols
) {
    nc_lmhead_q4_screen_body<1u, false>(nullptr, best_lb_buf, q4_w, q4_meta, nullptr, m_rows, n_rows, k_cols);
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

// Collects candidates whose certified UB clears the exact winner threshold and
// masks every rejected entry to -INFINITY in place.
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

// Exact FP8 rescore of the surviving candidates (non-overflowing rows only).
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
    uint32_t cnt = cand_count[r];
    if (cnt == 0u || cnt > max_cand) return;

    const float4* x_vec = reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * k_cols);
    const uint32_t* row_cands = cand_ids + static_cast<size_t>(r) * max_cand;
    float* out_row = logits + static_cast<size_t>(r) * n_rows;
    uint32_t stride_w = gridDim.x * 4u;
    uint32_t k16 = k_cols >> 4;

    for (uint32_t idx = blockIdx.x * 4u + warp; idx < cnt; idx += stride_w) {
        uint32_t v = row_cands[idx];
        const uint4* w_vec = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(v) * k_cols);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint32_t c = lane; c < k16; c += 32u) {
            uint4 w16 = w_vec[c];
            uint32_t base4 = c << 2;
            float4 x0 = x_vec[base4 + 0u];
            float4 x1 = x_vec[base4 + 1u];
            float4 x2 = x_vec[base4 + 2u];
            float4 x3 = x_vec[base4 + 3u];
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
            float sc = (row_scale != nullptr) ? row_scale[v] : 1.0f;
            out_row[v] = sum * sc;
        }
    }
}

// Exact FP8 rescore for rows whose candidate count overflowed `max_cand`: one warp
// per vocab row, the FP8 weight row is read once and applied to every overflowing
// activation row. Returns immediately when nothing overflowed.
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
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t v = blockIdx.x * (blockDim.x >> 5) + warp;
    if (v >= n_rows) return;

    uint32_t ov_mask = 0u;
    for (uint32_t r = 0u; r < m_rows && r < 16u; ++r) {
        if (cand_count[r] > max_cand) ov_mask |= (1u << r);
    }
    if (ov_mask == 0u) return;

    const uint4* w_vec = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(v) * k_cols);
    uint32_t k16 = k_cols >> 4;
    float acc[16] = {};
    for (uint32_t c = lane; c < k16; c += 32u) {
        uint4 w16 = w_vec[c];
        uint32_t base4 = c << 2;
        float4 d0 = decode_fp8x4(w16.x);
        float4 d1 = decode_fp8x4(w16.y);
        float4 d2 = decode_fp8x4(w16.z);
        float4 d3 = decode_fp8x4(w16.w);
        for (uint32_t r = 0u; r < m_rows && r < 16u; ++r) {
            if ((ov_mask & (1u << r)) == 0u) continue;
            const float4* x_vec = reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * k_cols);
            float4 x0 = x_vec[base4 + 0u];
            float4 x1 = x_vec[base4 + 1u];
            float4 x2 = x_vec[base4 + 2u];
            float4 x3 = x_vec[base4 + 3u];
            float a = acc[r];
            a = fmaf(d0.x, x0.x, a); a = fmaf(d0.y, x0.y, a); a = fmaf(d0.z, x0.z, a); a = fmaf(d0.w, x0.w, a);
            a = fmaf(d1.x, x1.x, a); a = fmaf(d1.y, x1.y, a); a = fmaf(d1.z, x1.z, a); a = fmaf(d1.w, x1.w, a);
            a = fmaf(d2.x, x2.x, a); a = fmaf(d2.y, x2.y, a); a = fmaf(d2.z, x2.z, a); a = fmaf(d2.w, x2.w, a);
            a = fmaf(d3.x, x3.x, a); a = fmaf(d3.y, x3.y, a); a = fmaf(d3.z, x3.z, a); a = fmaf(d3.w, x3.w, a);
            acc[r] = a;
        }
    }
    if (lane == 0u) {
        float sc = (row_scale != nullptr) ? row_scale[v] : 1.0f;
        for (uint32_t r = 0u; r < m_rows && r < 16u; ++r) {
            if ((ov_mask & (1u << r)) == 0u) continue;
            float s = wave32_sum(acc[r]);
            logits[static_cast<size_t>(r) * n_rows + v] = s * sc;
        }
    }
}
