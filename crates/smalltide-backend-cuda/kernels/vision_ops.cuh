// SmallTide CUDA (sm_120) Vision Tower Kernels (Inkling2VisionModel: BF16 Tensor Core GEMM,
// epilogue, LayerNorm, axial 2D RoPE, and full image attention).

#pragma once

__device__ __forceinline__ float vit_bf16(uint16_t h) {
    return __uint_as_float(static_cast<uint32_t>(h) << 16);
}

// Y[m][n] = sum_k bf16(X[m][k]) * W[n][k]: X f32 (rounded to bf16), W bf16, Y f32.
// Native Blackwell Tensor Core mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32.
// Grid: (ceil(N / 64), ceil(M / 128)), Block: 256 (8 warps, each 16 M rows x 64 N cols)
extern "C" __global__ void smalltide_vit_gemm_bf16(
    float* __restrict__ y, const float* __restrict__ x, const uint16_t* __restrict__ w,
    uint32_t m_rows, uint32_t n_rows, uint32_t k_cols
) {
    uint32_t warp = threadIdx.x >> 5, l = threadIdx.x & 31u;
    uint32_t g = l >> 2, tid = l & 3u;
    uint32_t m0 = blockIdx.y * 128u + warp * 16u;
    if (m0 >= m_rows) return;
    uint32_t n0 = blockIdx.x * 64u;

    uint32_t m_a = m0 + g, m_b = m0 + g + 8u;
    bool ok_a = m_a < m_rows, ok_b = m_b < m_rows;
    const float* xr0 = x + static_cast<size_t>(ok_a ? m_a : 0u) * k_cols;
    const float* xr1 = x + static_cast<size_t>(ok_b ? m_b : 0u) * k_cols;

    const uint16_t* wr_lo[4];
    const uint16_t* wr_hi[4];
    bool bok_lo[4], bok_hi[4];
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        uint32_t nl = n0 + 16u * j + g;
        uint32_t nh = nl + 8u;
        bok_lo[j] = nl < n_rows;
        bok_hi[j] = nh < n_rows;
        wr_lo[j] = w + static_cast<size_t>(bok_lo[j] ? nl : 0u) * k_cols;
        wr_hi[j] = w + static_cast<size_t>(bok_hi[j] ? nh : 0u) * k_cols;
    }

    MmaTile16x16 c[4];
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) c[j] = mma_zero();

    for (uint32_t k = 0u; k < k_cols; k += 16u) {
        uint32_t kb = k + tid * 4u;
        float4 xa = ok_a ? *reinterpret_cast<const float4*>(xr0 + kb) : make_float4(0, 0, 0, 0);
        float4 xb = ok_b ? *reinterpret_cast<const float4*>(xr1 + kb) : make_float4(0, 0, 0, 0);
        uint32_t a0 = pack_bf16x2_rne(xa.x, xa.y);
        uint32_t a2 = pack_bf16x2_rne(xa.z, xa.w);
        uint32_t a1 = pack_bf16x2_rne(xb.x, xb.y);
        uint32_t a3 = pack_bf16x2_rne(xb.z, xb.w);
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            uint2 blo = bok_lo[j] ? *reinterpret_cast<const uint2*>(wr_lo[j] + kb) : make_uint2(0u, 0u);
            uint2 bhi = bok_hi[j] ? *reinterpret_cast<const uint2*>(wr_hi[j] + kb) : make_uint2(0u, 0u);
            st_mma_16x16x16_bf16(c[j], a0, a1, a2, a3, blo.x, blo.y, bhi.x, bhi.y);
        }
    }

    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        uint32_t n_base = n0 + 16u * j;
        uint32_t c0 = n_base + tid * 2u;
        uint32_t c1 = c0 + 1u;
        uint32_t c2 = n_base + 8u + tid * 2u;
        uint32_t c3 = c2 + 1u;
        if (ok_a) {
            float* yr = y + static_cast<size_t>(m_a) * n_rows;
            if (c0 < n_rows) yr[c0] = c[j].v[0];
            if (c1 < n_rows) yr[c1] = c[j].v[1];
            if (c2 < n_rows) yr[c2] = c[j].v[4];
            if (c3 < n_rows) yr[c3] = c[j].v[5];
        }
        if (ok_b) {
            float* yr = y + static_cast<size_t>(m_b) * n_rows;
            if (c0 < n_rows) yr[c0] = c[j].v[2];
            if (c1 < n_rows) yr[c1] = c[j].v[3];
            if (c2 < n_rows) yr[c2] = c[j].v[6];
            if (c3 < n_rows) yr[c3] = c[j].v[7];
        }
    }
}

extern "C" __global__ void smalltide_vit_epilogue(
    float* out, const float* y, const uint16_t* __restrict__ bias, const uint16_t* __restrict__ gamma,
    const float* residual, uint32_t m_rows, uint32_t n_cols, uint32_t gelu
) {
    uint32_t n = blockIdx.x * 256u + threadIdx.x, r = blockIdx.y;
    if (n >= n_cols || r >= m_rows) return;
    size_t i = static_cast<size_t>(r) * n_cols + n;
    float t = y[i];
    if (bias != nullptr) t += vit_bf16(bias[n]);
    if (gelu == 1u) {
        t = 0.5f * t * (1.0f + erff(t * 0.70710678118654752f));
    } else if (gelu == 2u) {
        t = 0.5f * t * (1.0f + tanhf(0.7978845608028654f * (t + 0.044715f * t * t * t)));
    }
    if (gamma != nullptr) t *= vit_bf16(gamma[n]);
    if (residual != nullptr) t += residual[i];
    out[i] = t;
}

extern "C" __global__ void smalltide_vit_ln(
    float* out, const float* x, const uint16_t* __restrict__ w, const uint16_t* __restrict__ b,
    uint32_t rows, uint32_t n, float eps
) {
    uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + static_cast<size_t>(r) * n;
    float* orow = out + static_cast<size_t>(r) * n;
    __shared__ float s_part[8];
    __shared__ float s_stat[2];
    uint32_t lane = threadIdx.x & 31u, wid = threadIdx.x >> 5;
    float sum = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += 256u) sum += xr[i];
    sum = wave32_sum(sum);
    if (lane == 0u) s_part[wid] = sum;
    __syncthreads();
    if (threadIdx.x == 0u) {
        float t = 0.0f;
        for (uint32_t i = 0u; i < 8u; ++i) t += s_part[i];
        s_stat[0] = t / static_cast<float>(n);
    }
    __syncthreads();
    float mean = s_stat[0];
    float sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += 256u) {
        float d = xr[i] - mean;
        sq += d * d;
    }
    sq = wave32_sum(sq);
    __syncthreads();
    if (lane == 0u) s_part[wid] = sq;
    __syncthreads();
    if (threadIdx.x == 0u) {
        float t = 0.0f;
        for (uint32_t i = 0u; i < 8u; ++i) t += s_part[i];
        s_stat[1] = rsqrtf(t / static_cast<float>(n) + eps);
    }
    __syncthreads();
    float rstd = s_stat[1];
    for (uint32_t i = threadIdx.x; i < n; i += 256u) {
        orow[i] = (xr[i] - mean) * rstd * vit_bf16(w[i]) + vit_bf16(b[i]);
    }
}

extern "C" __global__ void smalltide_vit_rope(
    float* qkv, uint32_t n_rows, uint32_t heads, const float* __restrict__ cs, const float* __restrict__ sn
) {
    uint32_t r = blockIdx.x;
    if (r >= n_rows) return;
    uint32_t width = heads * 64u;
    float* row = qkv + static_cast<size_t>(r) * 3u * width;
    uint32_t pairs = heads * 32u * 2u;
    for (uint32_t pi = threadIdx.x; pi < pairs; pi += 256u) {
        uint32_t which = pi / (heads * 32u);
        uint32_t in = pi % (heads * 32u);
        uint32_t j = in & 31u;
        float* p = row + which * width + (in >> 5) * 64u + 2u * j;
        float c = cs[static_cast<size_t>(r) * 32u + j], s = sn[static_cast<size_t>(r) * 32u + j];
        float x1 = p[0], x2 = p[1];
        p[0] = x1 * c - x2 * s;
        p[1] = x2 * c + x1 * s;
    }
}

extern "C" __global__ void __launch_bounds__(64) smalltide_vit_attn(
    float* __restrict__ out, const float* __restrict__ qkv, uint32_t n_rows, uint32_t heads
) {
    __shared__ float s_k[32 * 64];
    __shared__ float s_v[32 * 64];
    uint32_t t = threadIdx.x, hd = blockIdx.y;
    uint32_t qi = blockIdx.x * 64u + t;
    bool ok = qi < n_rows;
    size_t stride = static_cast<size_t>(heads) * 64u * 3u;
    size_t k_off = static_cast<size_t>(heads) * 64u + hd * 64u;
    size_t v_off = static_cast<size_t>(heads) * 128u + hd * 64u;
    float q[64], acc[64];
    const float* qr = qkv + static_cast<size_t>(ok ? qi : 0u) * stride + hd * 64u;
    #pragma unroll
    for (uint32_t d = 0u; d < 64u; ++d) {
        q[d] = qr[d] * 0.125f;
        acc[d] = 0.0f;
    }
    float m = -1.0e30f, l = 0.0f;
    for (uint32_t k0 = 0u; k0 < n_rows; k0 += 32u) {
        uint32_t tn = min(32u, n_rows - k0);
        for (uint32_t r = 0u; r < tn; ++r) {
            const float* kr = qkv + static_cast<size_t>(k0 + r) * stride;
            s_k[r * 64u + t] = kr[k_off + t];
            s_v[r * 64u + t] = kr[v_off + t];
        }
        __syncthreads();
        for (uint32_t r = 0u; r < tn; ++r) {
            const float* kk = s_k + r * 64u;
            const float* vv = s_v + r * 64u;
            float s = 0.0f;
            #pragma unroll
            for (uint32_t d = 0u; d < 64u; ++d) s = fmaf(q[d], kk[d], s);
            if (s > m) {
                float sc = __expf(m - s);
                l *= sc;
                #pragma unroll
                for (uint32_t d = 0u; d < 64u; ++d) acc[d] *= sc;
                m = s;
            }
            float p = __expf(s - m);
            l += p;
            #pragma unroll
            for (uint32_t d = 0u; d < 64u; ++d) acc[d] = fmaf(p, vv[d], acc[d]);
        }
        __syncthreads();
    }
    if (ok) {
        float inv = 1.0f / l;
        float* o = out + static_cast<size_t>(qi) * heads * 64u + hd * 64u;
        #pragma unroll
        for (uint32_t d = 0u; d < 64u; ++d) o[d] = acc[d] * inv;
    }
}

// NeoX half-split 2D RoPE on q and k of qkv [N][3][H][head_dim] in place (e.g. Qwen4 ViT hd=72).
// Grid: (N), Block: 256.
extern "C" __global__ void smalltide_vit_rope_neox(
    float* qkv, uint32_t n_rows, uint32_t heads, uint32_t head_dim,
    const float* __restrict__ cs, const float* __restrict__ sn
) {
    uint32_t r = blockIdx.x;
    if (r >= n_rows) return;
    uint32_t half = head_dim >> 1;
    uint32_t width = heads * head_dim;
    float* row = qkv + static_cast<size_t>(r) * 3u * width;
    uint32_t pairs = heads * half * 2u;
    for (uint32_t pi = threadIdx.x; pi < pairs; pi += 256u) {
        uint32_t which = pi / (heads * half);
        uint32_t in = pi % (heads * half);
        uint32_t hd = in / half;
        uint32_t j = in % half;
        float* p = row + which * width + hd * head_dim;
        float c = cs[static_cast<size_t>(r) * half + j];
        float s = sn[static_cast<size_t>(r) * half + j];
        float x1 = p[j], x2 = p[j + half];
        p[j]        = x1 * c - x2 * s;
        p[j + half] = x2 * c + x1 * s;
    }
}

// Full bidirectional image attention for head_dim = 72 (Qwen4 ViT: 16 heads x 72, scale = 1/sqrt(72)).
// Grid: (ceil(N / 64), H), Block: 64.
extern "C" __global__ void __launch_bounds__(64) smalltide_vit_attn_hd72(
    float* __restrict__ out, const float* __restrict__ qkv, uint32_t n_rows, uint32_t heads
) {
    __shared__ float s_k[16 * 72];
    __shared__ float s_v[16 * 72];
    uint32_t t = threadIdx.x, hd = blockIdx.y;
    uint32_t qi = blockIdx.x * 64u + t;
    bool ok = qi < n_rows;
    size_t stride = static_cast<size_t>(heads) * 72u * 3u;
    size_t k_off = static_cast<size_t>(heads) * 72u + hd * 72u;
    size_t v_off = static_cast<size_t>(heads) * 144u + hd * 72u;
    float q[72], acc[72];
    const float* qr = qkv + static_cast<size_t>(ok ? qi : 0u) * stride + hd * 72u;
    const float scale = 0.11785113019775793f; // 1 / sqrt(72)
    #pragma unroll
    for (uint32_t d = 0u; d < 72u; ++d) {
        q[d] = qr[d] * scale;
        acc[d] = 0.0f;
    }
    float m = -1.0e30f, l = 0.0f;
    for (uint32_t k0 = 0u; k0 < n_rows; k0 += 16u) {
        uint32_t tn = min(16u, n_rows - k0);
        for (uint32_t r = 0u; r < tn; ++r) {
            const float* kr = qkv + static_cast<size_t>(k0 + r) * stride;
            s_k[r * 72u + t] = kr[k_off + t];
            s_v[r * 72u + t] = kr[v_off + t];
            if (t < 8u) {
                s_k[r * 72u + 64u + t] = kr[k_off + 64u + t];
                s_v[r * 72u + 64u + t] = kr[v_off + 64u + t];
            }
        }
        __syncthreads();
        for (uint32_t r = 0u; r < tn; ++r) {
            const float* kk = s_k + r * 72u;
            const float* vv = s_v + r * 72u;
            float s = 0.0f;
            #pragma unroll
            for (uint32_t d = 0u; d < 72u; ++d) s = fmaf(q[d], kk[d], s);
            if (s > m) {
                float sc = __expf(m - s);
                l *= sc;
                #pragma unroll
                for (uint32_t d = 0u; d < 72u; ++d) acc[d] *= sc;
                m = s;
            }
            float p = __expf(s - m);
            l += p;
            #pragma unroll
            for (uint32_t d = 0u; d < 72u; ++d) acc[d] = fmaf(p, vv[d], acc[d]);
        }
        __syncthreads();
    }
    if (ok) {
        float inv = 1.0f / l;
        float* o = out + static_cast<size_t>(qi) * heads * 72u + hd * 72u;
        #pragma unroll
        for (uint32_t d = 0u; d < 72u; ++d) o[d] = acc[d] * inv;
    }
}

// ---------------------------------------------------------------------------
// Pixtral ViT (Mistral 5 Nano / NemoChonk vision tower): RMSNorm without bias, interleaved-pair
// 2D RoPE, and full bidirectional attention for head_dim = 128.
// ---------------------------------------------------------------------------

// RMSNorm over `rows` rows of `n`: out = x * rsqrt(mean(x^2) + eps) * w (bf16 [n]). `out` may be `x`.
// Grid: (rows), Block: 256.
extern "C" __global__ void smalltide_vit_rms(
    float* out, const float* x, const uint16_t* __restrict__ w, uint32_t rows, uint32_t n, float eps
) {
    uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + static_cast<size_t>(r) * n;
    float* orow = out + static_cast<size_t>(r) * n;
    __shared__ float s_part[8];
    __shared__ float s_rstd;
    uint32_t lane = threadIdx.x & 31u, wid = threadIdx.x >> 5;
    float sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += 256u) {
        float v = xr[i];
        sq += v * v;
    }
    sq = wave32_sum(sq);
    if (lane == 0u) s_part[wid] = sq;
    __syncthreads();
    if (threadIdx.x == 0u) {
        float t = 0.0f;
        for (uint32_t i = 0u; i < 8u; ++i) t += s_part[i];
        s_rstd = rsqrtf(t / static_cast<float>(n) + eps);
    }
    __syncthreads();
    float rstd = s_rstd;
    for (uint32_t i = threadIdx.x; i < n; i += 256u) {
        orow[i] = xr[i] * rstd * vit_bf16(w[i]);
    }
}

// Interleaved-pair (complex) 2D RoPE on q and k of qkv [N][3][H][head_dim] in place: pair j is
// dims (2j, 2j+1), rotated by cs / sn f32 [N][head_dim / 2]. Grid: (N), Block: 256.
extern "C" __global__ void smalltide_vit_rope_il(
    float* qkv, uint32_t n_rows, uint32_t heads, uint32_t head_dim,
    const float* __restrict__ cs, const float* __restrict__ sn
) {
    uint32_t r = blockIdx.x;
    if (r >= n_rows) return;
    uint32_t half = head_dim >> 1;
    uint32_t width = heads * head_dim;
    float* row = qkv + static_cast<size_t>(r) * 3u * width;
    uint32_t pairs = heads * half * 2u;
    for (uint32_t pi = threadIdx.x; pi < pairs; pi += 256u) {
        uint32_t which = pi / (heads * half);
        uint32_t in = pi % (heads * half);
        uint32_t hd = in / half;
        uint32_t j = in % half;
        float* p = row + which * width + hd * head_dim + 2u * j;
        float c = cs[static_cast<size_t>(r) * half + j];
        float s = sn[static_cast<size_t>(r) * half + j];
        float x1 = p[0], x2 = p[1];
        p[0] = x1 * c - x2 * s;
        p[1] = x2 * c + x1 * s;
    }
}

// Full bidirectional image attention for head_dim = 128 on BF16 Tensor Cores (FlashAttention-2
// style online softmax, f32 accumulate; Pixtral: scale 1/sqrt(128)): qkv [N][3][H][128] f32 ->
// out [N][H][128] f32. A block is 4 warps x 16 queries; key tiles of 64 are staged in shared memory
// as BF16 (K row-major, V transposed, rows padded so fragment reads are bank-conflict free). P is
// fed back to the PV mma straight from the QK^T accumulators.
// Grid: (ceil(N / 64), H), Block: 128.
#define VA_KT 64u
#define VA_KS 136u
#define VA_VS 72u
extern "C" __global__ void __launch_bounds__(128) smalltide_vit_attn_hd128(
    float* __restrict__ out, const float* __restrict__ qkv, uint32_t n_rows, uint32_t heads
) {
    __shared__ __align__(16) uint16_t s_k[VA_KT * VA_KS];
    __shared__ __align__(16) uint16_t s_vt[128u * VA_VS];
    uint32_t warp = threadIdx.x >> 5, l = threadIdx.x & 31u, g = l >> 2, t = l & 3u;
    uint32_t hd = blockIdx.y;
    size_t stride = static_cast<size_t>(heads) * 384u;
    size_t k_off = static_cast<size_t>(heads) * 128u + hd * 128u;
    size_t v_off = static_cast<size_t>(heads) * 256u + hd * 128u;
    uint32_t q0 = blockIdx.x * 64u + warp * 16u;
    uint32_t qa = q0 + g, qb = q0 + g + 8u;
    bool oka = qa < n_rows, okb = qb < n_rows;
    const float* qra = qkv + static_cast<size_t>(oka ? qa : 0u) * stride + hd * 128u;
    const float* qrb = qkv + static_cast<size_t>(okb ? qb : 0u) * stride + hd * 128u;

    uint32_t qf[8][4];
    #pragma unroll
    for (uint32_t ks = 0u; ks < 8u; ++ks) {
        uint32_t d0 = ks * 16u + 2u * t;
        float2 a0 = oka ? *reinterpret_cast<const float2*>(qra + d0) : make_float2(0.f, 0.f);
        float2 a2 = oka ? *reinterpret_cast<const float2*>(qra + d0 + 8u) : make_float2(0.f, 0.f);
        float2 b0 = okb ? *reinterpret_cast<const float2*>(qrb + d0) : make_float2(0.f, 0.f);
        float2 b2 = okb ? *reinterpret_cast<const float2*>(qrb + d0 + 8u) : make_float2(0.f, 0.f);
        qf[ks][0] = pack_bf16x2_rne(a0.x, a0.y);
        qf[ks][1] = pack_bf16x2_rne(b0.x, b0.y);
        qf[ks][2] = pack_bf16x2_rne(a2.x, a2.y);
        qf[ks][3] = pack_bf16x2_rne(b2.x, b2.y);
    }

    MmaTile16x16 o[8];
    #pragma unroll
    for (uint32_t dj = 0u; dj < 8u; ++dj) o[dj] = mma_zero();
    float m_a = -INFINITY, m_b = -INFINITY, l_a = 0.0f, l_b = 0.0f;
    const float sl2 = 0.08838834764831845f * 1.4426950408889634f; // 1/sqrt(128) * log2(e)

    for (uint32_t k0 = 0u; k0 < n_rows; k0 += VA_KT) {
        __syncthreads();
        for (uint32_t i = threadIdx.x; i < VA_KT * 32u; i += 128u) {
            uint32_t r = i >> 5, c4 = (i & 31u) * 4u;
            uint32_t key = k0 + r;
            float4 kv = key < n_rows ? *reinterpret_cast<const float4*>(qkv + static_cast<size_t>(key) * stride + k_off + c4)
                                     : make_float4(0.f, 0.f, 0.f, 0.f);
            *reinterpret_cast<uint2*>(s_k + r * VA_KS + c4) = make_uint2(pack_bf16x2_rne(kv.x, kv.y), pack_bf16x2_rne(kv.z, kv.w));
        }
        for (uint32_t i = threadIdx.x; i < VA_KT * 32u; i += 128u) {
            uint32_t r = i & (VA_KT - 1u), c4 = (i / VA_KT) * 4u;
            uint32_t key = k0 + r;
            float4 vv = key < n_rows ? *reinterpret_cast<const float4*>(qkv + static_cast<size_t>(key) * stride + v_off + c4)
                                     : make_float4(0.f, 0.f, 0.f, 0.f);
            s_vt[(c4 + 0u) * VA_VS + r] = f32_to_bf16_rne(vv.x);
            s_vt[(c4 + 1u) * VA_VS + r] = f32_to_bf16_rne(vv.y);
            s_vt[(c4 + 2u) * VA_VS + r] = f32_to_bf16_rne(vv.z);
            s_vt[(c4 + 3u) * VA_VS + r] = f32_to_bf16_rne(vv.w);
        }
        __syncthreads();

        MmaTile16x16 s[4];
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) s[j] = mma_zero();
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint16_t* klo = s_k + (j * 16u + g) * VA_KS + ks * 16u + 2u * t;
                const uint16_t* khi = klo + 8u * VA_KS;
                st_mma_16x16x16_bf16(s[j], qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3],
                    *reinterpret_cast<const uint32_t*>(klo), *reinterpret_cast<const uint32_t*>(klo + 8u),
                    *reinterpret_cast<const uint32_t*>(khi), *reinterpret_cast<const uint32_t*>(khi + 8u));
            }
        }

        float mx_a = m_a, mx_b = m_b;
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            uint32_t kb = k0 + j * 16u + 2u * t;
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                uint32_t key = kb + (e & 1u) + ((e >> 2) << 3);
                float v = key < n_rows ? s[j].v[e] * sl2 : -INFINITY;
                s[j].v[e] = v;
                if ((e & 2u) == 0u) mx_a = fmaxf(mx_a, v); else mx_b = fmaxf(mx_b, v);
            }
        }
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 1));
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 2));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 1));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 2));
        float al_a = exp2f(m_a - mx_a), al_b = exp2f(m_b - mx_b);
        m_a = mx_a;
        m_b = mx_b;
        float sum_a = 0.0f, sum_b = 0.0f;
        uint32_t pf[4][4];
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            float p[8];
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                p[e] = exp2f(s[j].v[e] - (((e & 2u) == 0u) ? mx_a : mx_b));
                if ((e & 2u) == 0u) sum_a += p[e]; else sum_b += p[e];
            }
            pf[j][0] = pack_bf16x2_rne(p[0], p[1]);
            pf[j][1] = pack_bf16x2_rne(p[2], p[3]);
            pf[j][2] = pack_bf16x2_rne(p[4], p[5]);
            pf[j][3] = pack_bf16x2_rne(p[6], p[7]);
        }
        l_a = l_a * al_a + sum_a;
        l_b = l_b * al_b + sum_b;
        #pragma unroll
        for (uint32_t dj = 0u; dj < 8u; ++dj) {
            o[dj].v[0] *= al_a; o[dj].v[1] *= al_a; o[dj].v[4] *= al_a; o[dj].v[5] *= al_a;
            o[dj].v[2] *= al_b; o[dj].v[3] *= al_b; o[dj].v[6] *= al_b; o[dj].v[7] *= al_b;
        }
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            #pragma unroll
            for (uint32_t dj = 0u; dj < 8u; ++dj) {
                const uint16_t* vlo = s_vt + (dj * 16u + g) * VA_VS + j * 16u + 2u * t;
                const uint16_t* vhi = vlo + 8u * VA_VS;
                st_mma_16x16x16_bf16(o[dj], pf[j][0], pf[j][1], pf[j][2], pf[j][3],
                    *reinterpret_cast<const uint32_t*>(vlo), *reinterpret_cast<const uint32_t*>(vlo + 8u),
                    *reinterpret_cast<const uint32_t*>(vhi), *reinterpret_cast<const uint32_t*>(vhi + 8u));
            }
        }
    }

    l_a += __shfl_xor_sync(0xffffffffu, l_a, 1);
    l_a += __shfl_xor_sync(0xffffffffu, l_a, 2);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 1);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 2);
    float ia = 1.0f / l_a, ib = 1.0f / l_b;
    #pragma unroll
    for (uint32_t dj = 0u; dj < 8u; ++dj) {
        uint32_t c0 = dj * 16u + 2u * t, c2 = c0 + 8u;
        if (oka) {
            float* orow = out + static_cast<size_t>(qa) * heads * 128u + hd * 128u;
            *reinterpret_cast<float2*>(orow + c0) = make_float2(o[dj].v[0] * ia, o[dj].v[1] * ia);
            *reinterpret_cast<float2*>(orow + c2) = make_float2(o[dj].v[4] * ia, o[dj].v[5] * ia);
        }
        if (okb) {
            float* orow = out + static_cast<size_t>(qb) * heads * 128u + hd * 128u;
            *reinterpret_cast<float2*>(orow + c0) = make_float2(o[dj].v[2] * ib, o[dj].v[3] * ib);
            *reinterpret_cast<float2*>(orow + c2) = make_float2(o[dj].v[6] * ib, o[dj].v[7] * ib);
        }
    }
}
