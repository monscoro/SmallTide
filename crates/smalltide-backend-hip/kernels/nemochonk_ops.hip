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
    uint32_t top_k
) {
    uint32_t wi = blockIdx.x;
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
        if (sub == 0u && out_row < N) {
            if (IS_W1) {
                _Float16* dst = reinterpret_cast<_Float16*>(out_ptr);
                dst[static_cast<size_t>(q0) * N + out_row] = (_Float16)nc_clamped_relu2(acc, 16.0f);
            } else {
                float* dst = reinterpret_cast<float*>(out_ptr);
                dst[static_cast<size_t>(q0) * N + out_row] = acc;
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

    if (!b_ok) return;
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        uint32_t mm = half_ * 8u + i;
        if (mm < np) {
            size_t dst_idx = static_cast<size_t>(s_pairs[mm]) * N + out_col;
            if (IS_W1) {
                reinterpret_cast<_Float16*>(out_ptr)[dst_idx] = (_Float16)nc_clamped_relu2(c[i], 16.0f);
            } else {
                reinterpret_cast<float*>(out_ptr)[dst_idx] = c[i];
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
            if (k_rel < chunk_len) {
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
                    uint32_t idx = w_beg;
                    for (; idx + 7u < w_end; idx += 8u) {
                        uint32_t ka = k_chunk + static_cast<uint32_t>(smem.nz_k[idx + sub]);
                        uint32_t kb = k_chunk + static_cast<uint32_t>(smem.nz_k[idx + 4u + sub]);
                        uint32_t wa = *reinterpret_cast<const uint32_t*>(w2_base + static_cast<size_t>(ka) * w2_k_stride + w2_col_off);
                        uint32_t wb = *reinterpret_cast<const uint32_t*>(w2_base + static_cast<size_t>(kb) * w2_k_stride + w2_col_off);
                        float ma = static_cast<float>(mid0[ka]);
                        float mb = static_cast<float>(mid0[kb]);

                        uint32_t ga = ka >> 5;
                        if (ga != cur_g) {
                            cur_g = ga;
                            decode_sc8(*reinterpret_cast<const uint2*>(s2_base + static_cast<size_t>(ga) * s2_g_stride + s2_col_off));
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
                            decode_sc8(*reinterpret_cast<const uint2*>(s2_base + static_cast<size_t>(gb) * s2_g_stride + s2_col_off));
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
                            uint32_t w8 = *reinterpret_cast<const uint32_t*>(w2_base + static_cast<size_t>(k) * w2_k_stride + w2_col_off);
                            float m0 = static_cast<float>(mid0[k]);
                            uint32_t g = k >> 5;
                            if (g != cur_g) {
                                cur_g = g;
                                decode_sc8(*reinterpret_cast<const uint2*>(s2_base + static_cast<size_t>(g) * s2_g_stride + s2_col_off));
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
                            uint32_t w8 = *reinterpret_cast<const uint32_t*>(w2_base + static_cast<size_t>(k) * w2_k_stride + w2_col_off);
                            float m0 = static_cast<float>(mid0[k]);
                            float m1 = static_cast<float>(mid1[k]);
                            float m2 = (r_cnt > 2u) ? static_cast<float>(mid2[k]) : 0.0f;
                            float m3 = (r_cnt > 3u) ? static_cast<float>(mid3[k]) : 0.0f;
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
extern "C" __global__ void smalltide_nemochonk_moe_w2_mxfp4_grouped(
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
                    float4 v = t4[static_cast<size_t>(k) * h4 + tid];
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
            float4 wv = reinterpret_cast<const float4*>(norm_w)[tid];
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
