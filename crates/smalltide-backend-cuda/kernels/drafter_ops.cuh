// SmallTide CUDA (sm_120) Speculative Drafter Kernels:
// DSpark (Inkling-2 mtp.safetensors) + DFlash 2 (5-layer sliding-window GQA-4 + 2-tap conv + Top-16).

#pragma once

extern "C" __global__ void smalltide_dspark_mix_rms(
    float* __restrict__ out, const float* __restrict__ taps, uint32_t tap_stride, float a0, float a1, float a2, float a3,
    const float* __restrict__ w, uint32_t D, float eps
) {
    __shared__ float red[32];
    uint32_t r = blockIdx.x, t = threadIdx.x;
    float v[3];
    float sq = 0.0f;
    #pragma unroll
    for (uint32_t e = 0u; e < 3u; ++e) {
        uint32_t d = t + e * blockDim.x;
        float m = 0.0f;
        if (d < D) {
            size_t base = static_cast<size_t>(r) * D + d, ts = static_cast<size_t>(tap_stride) * D;
            m = taps[base] * a0 + taps[ts + base] * a1 + taps[2u * ts + base] * a2 + taps[3u * ts + base] * a3;
        }
        v[e] = m;
        sq = fmaf(m, m, sq);
    }
    sq = wave32_sum(sq);
    if ((t & 31u) == 0u) red[t >> 5] = sq;
    __syncthreads();
    if (t < 32u) {
        float s = (t < (blockDim.x >> 5)) ? red[t] : 0.0f;
        s = wave32_sum(s);
        if (t == 0u) red[0] = s;
    }
    __syncthreads();
    float inv = rsqrtf(red[0] / static_cast<float>(D) + eps);
    #pragma unroll
    for (uint32_t e = 0u; e < 3u; ++e) {
        uint32_t d = t + e * blockDim.x;
        if (d < D) out[static_cast<size_t>(r) * D + d] = v[e] * inv * w[d];
    }
}

__device__ __forceinline__ void dspark_head_norm_rope_impl(
    float* __restrict__ x, const float* __restrict__ w, uint32_t nh, uint32_t pos0, float log2_theta, float eps
) {
    __shared__ float red[2];
    uint32_t h = blockIdx.x, r = blockIdx.y, i = threadIdx.x;
    float* p = x + (static_cast<size_t>(r) * nh + h) * 128u;
    float a = p[i], b = p[i + 64u];
    float sq = wave32_sum(a * a + b * b);
    if ((i & 31u) == 0u) red[i >> 5] = sq;
    __syncthreads();
    float inv = rsqrtf((red[0] + red[1]) / 128.0f + eps);
    a = a * inv * w[i];
    b = b * inv * w[i + 64u];
    float inv_freq = exp2f(-log2_theta * (2.0f * static_cast<float>(i)) / 128.0f);
    float ang = static_cast<float>(pos0 + r) * inv_freq;
    float sn, cs;
    sincosf(ang, &sn, &cs);
    p[i] = a * cs - b * sn;
    p[i + 64u] = b * cs + a * sn;
}

extern "C" __global__ void smalltide_dspark_head_norm_rope(
    float* __restrict__ x, const float* __restrict__ w, uint32_t nh, uint32_t pos0, float log2_theta, float eps
) {
    dspark_head_norm_rope_impl(x, w, nh, pos0, log2_theta, eps);
}

extern "C" __global__ void smalltide_dspark_head_norm_rope_posdev(
    float* __restrict__ x, const float* __restrict__ w, uint32_t nh, const uint32_t* __restrict__ pos0_dev, float log2_theta, float eps
) {
    dspark_head_norm_rope_impl(x, w, nh, __ldg(pos0_dev), log2_theta, eps);
}

extern "C" __global__ void smalltide_dspark_ctx_store(
    __half* __restrict__ kc, __half* __restrict__ vc, const float* __restrict__ k, const float* __restrict__ v,
    uint32_t pos0, uint32_t ring, uint32_t dim
) {
    uint32_t r = blockIdx.x;
    uint32_t pos = pos0 + r;
    uint32_t slot = (ring != 0u) ? (pos % ring) : pos;
    for (uint32_t d = threadIdx.x; d < dim; d += blockDim.x) {
        kc[static_cast<size_t>(slot) * dim + d] = __float2half_rn(k[static_cast<size_t>(r) * dim + d]);
        vc[static_cast<size_t>(slot) * dim + d] = __float2half_rn(v[static_cast<size_t>(r) * dim + d]);
    }
}

extern "C" __global__ void smalltide_dspark_attn(
    float* __restrict__ out, const float* __restrict__ q, const float* __restrict__ kb, const float* __restrict__ vb,
    const __half* __restrict__ kc, const __half* __restrict__ vc, uint32_t P, uint32_t lo, uint32_t ring,
    uint32_t nh, uint32_t nkv, uint32_t nblk, float scale
) {
    uint32_t h = blockIdx.x, r = blockIdx.y;
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    uint32_t kvh = h / (nh / nkv);
    uint32_t kvd = nkv * 128u;
    float4 qv = reinterpret_cast<const float4*>(q + (static_cast<size_t>(r) * nh + h) * 128u)[lane];
    uint32_t nctx = (P > lo) ? (P - lo) : 0u;
    uint32_t total = nctx + nblk;
    float m = -1e30f, l = 0.0f;
    float4 o = make_float4(0, 0, 0, 0);
    for (uint32_t j = warp; j < total; j += 8u) {
        float4 kv4, vv4;
        if (j < nctx) {
            uint32_t pos = lo + j;
            uint32_t slot = (ring != 0u) ? (pos % ring) : pos;
            const __half* kp = kc + static_cast<size_t>(slot) * kvd + kvh * 128u + lane * 4u;
            const __half* vp = vc + static_cast<size_t>(slot) * kvd + kvh * 128u + lane * 4u;
            kv4 = make_float4(__half2float(kp[0]), __half2float(kp[1]), __half2float(kp[2]), __half2float(kp[3]));
            vv4 = make_float4(__half2float(vp[0]), __half2float(vp[1]), __half2float(vp[2]), __half2float(vp[3]));
        } else {
            uint32_t br = j - nctx;
            kv4 = reinterpret_cast<const float4*>(kb + static_cast<size_t>(br) * kvd + kvh * 128u)[lane];
            vv4 = reinterpret_cast<const float4*>(vb + static_cast<size_t>(br) * kvd + kvh * 128u)[lane];
        }
        float sc = wave32_sum(qv.x * kv4.x + qv.y * kv4.y + qv.z * kv4.z + qv.w * kv4.w) * scale;
        float mn = fmaxf(m, sc);
        float al = __expf(m - mn), pr = __expf(sc - mn);
        l = l * al + pr;
        m = mn;
        o.x = fmaf(vv4.x, pr, o.x * al); o.y = fmaf(vv4.y, pr, o.y * al);
        o.z = fmaf(vv4.z, pr, o.z * al); o.w = fmaf(vv4.w, pr, o.w * al);
    }
    __shared__ float s_m[8], s_l[8];
    __shared__ float4 s_o[8][32];
    if (lane == 0u) { s_m[warp] = m; s_l[warp] = l; }
    s_o[warp][lane] = o;
    __syncthreads();
    if (warp == 0u) {
        float mb = -1e30f;
        for (uint32_t w = 0u; w < 8u; ++w) if (s_l[w] > 0.0f) mb = fmaxf(mb, s_m[w]);
        float lb = 0.0f;
        float4 ob = make_float4(0, 0, 0, 0);
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (s_l[w] > 0.0f) {
                float f = __expf(s_m[w] - mb);
                lb += s_l[w] * f;
                float4 ow = s_o[w][lane];
                ob.x = fmaf(ow.x, f, ob.x); ob.y = fmaf(ow.y, f, ob.y); ob.z = fmaf(ow.z, f, ob.z); ob.w = fmaf(ow.w, f, ob.w);
            }
        }
        float inv = (lb > 0.0f) ? 1.0f / lb : 0.0f;
        reinterpret_cast<float4*>(out + (static_cast<size_t>(r) * nh + h) * 128u)[lane] = make_float4(ob.x * inv, ob.y * inv, ob.z * inv, ob.w * inv);
    }
}

extern "C" __global__ void smalltide_silu_mul(float* __restrict__ out, const float* __restrict__ g, const float* __restrict__ u, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = g[i];
    out[i] = x / (1.0f + __expf(-x)) * u[i];
}

extern "C" __global__ void smalltide_dspark_z(
    float* __restrict__ z, const float* __restrict__ state, const uint16_t* __restrict__ w1, const uint32_t* __restrict__ drafts,
    uint32_t step, uint32_t anchor, const float* __restrict__ h, const float* __restrict__ frnn, uint32_t R, uint32_t D
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t n = 2u * R + 2u * D;
    if (i >= n) return;
    float v;
    if (i < R) {
        v = state[i];
    } else if (i < 2u * R) {
        uint32_t prev = (step == 0u) ? anchor : drafts[step - 1u];
        v = __uint_as_float(static_cast<uint32_t>(w1[static_cast<size_t>(prev) * R + (i - R)]) << 16);
    } else if (i < 2u * R + D) {
        v = h[i - 2u * R];
    } else {
        v = frnn[i - 2u * R - D];
    }
    z[i] = v;
}

extern "C" __global__ void smalltide_dspark_cell(
    float* __restrict__ state, float* __restrict__ latent, const float* __restrict__ raw, const float* __restrict__ bias, uint32_t R
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= R) return;
    float g = raw[i] + bias[i], c = raw[R + i] + bias[R + i], o = raw[2u * R + i] + bias[2u * R + i];
    float gate = 1.0f / (1.0f + __expf(-g));
    latent[i] = tanhf(o);
    state[i] = gate * state[i] + (1.0f - gate) * tanhf(c);
}

extern "C" __global__ void smalltide_dspark_logits_argmax(
    float* __restrict__ pmax, uint32_t* __restrict__ pidx, const float* __restrict__ base, const float* __restrict__ fold_b,
    const __half* __restrict__ fold, const float* __restrict__ latent, uint32_t V, uint32_t R, float cap
) {
    __shared__ float s_lat[256];
    __shared__ float s_v[8];
    __shared__ uint32_t s_i[8];
    for (uint32_t i = threadIdx.x; i < R; i += blockDim.x) s_lat[i] = latent[i];
    __syncthreads();
    uint32_t v = blockIdx.x * blockDim.x + threadIdx.x;
    float y = -INFINITY;
    if (v < V) {
        float acc = base[v] + fold_b[v];
        for (uint32_t r = 0u; r < R; ++r) acc = fmaf(s_lat[r], __half2float(fold[static_cast<size_t>(r) * V + v]), acc);
        y = cap * tanhf(acc / cap);
    }
    uint32_t bi = (v < V) ? v : 0xFFFFFFFFu;
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, y, o);
        uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
        if (ov > y || (ov == y && oi < bi)) { y = ov; bi = oi; }
    }
    uint32_t w = threadIdx.x >> 5;
    if ((threadIdx.x & 31u) == 0u) { s_v[w] = y; s_i[w] = bi; }
    __syncthreads();
    if (threadIdx.x == 0u) {
        float bv = s_v[0];
        uint32_t bb = s_i[0];
        for (uint32_t k = 1u; k < (blockDim.x >> 5); ++k) if (s_v[k] > bv || (s_v[k] == bv && s_i[k] < bb)) { bv = s_v[k]; bb = s_i[k]; }
        pmax[blockIdx.x] = bv;
        pidx[blockIdx.x] = bb;
    }
}

extern "C" __global__ void smalltide_dspark_argmax_final(
    uint32_t* __restrict__ drafts, uint32_t step, const float* __restrict__ pmax, const uint32_t* __restrict__ pidx, uint32_t n
) {
    float bv = -INFINITY;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        float v = pmax[i];
        uint32_t ix = pidx[i];
        if (v > bv || (v == bv && ix < bi)) { bv = v; bi = ix; }
    }
    __shared__ float sv[32];
    __shared__ uint32_t si[32];
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
        uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    uint32_t w = threadIdx.x >> 5, l = threadIdx.x & 31u;
    if (l == 0u) { sv[w] = bv; si[w] = bi; }
    __syncthreads();
    if (w == 0u) {
        bv = (l < (blockDim.x >> 5)) ? sv[l] : -INFINITY;
        bi = (l < (blockDim.x >> 5)) ? si[l] : 0xFFFFFFFFu;
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (l == 0u) drafts[step] = bi;
    }
}

extern "C" __global__ void smalltide_dspark_quant_fold_fp8(
    uint8_t* __restrict__ dst, float* __restrict__ scales, const float* __restrict__ src,
    uint32_t V, uint32_t V_pad
) {
    __shared__ float s_mx[32];
    __shared__ float s_inv;
    uint32_t r = blockIdx.x, t = threadIdx.x;
    const float* row = src + static_cast<size_t>(r) * V;
    float mx = 0.0f;
    for (uint32_t v = t; v < V; v += blockDim.x) mx = fmaxf(mx, fabsf(row[v]));
    mx = wave32_max(mx);
    if ((t & 31u) == 0u) s_mx[t >> 5] = mx;
    __syncthreads();
    if (t < 32u) {
        float m = wave32_max(s_mx[t]);
        if (t == 0u) {
            float sc = (m > 1e-12f) ? (m / 448.0f) : 1.0f;
            scales[r] = sc;
            s_inv = (m > 1e-12f) ? (448.0f / m) : 0.0f;
        }
    }
    __syncthreads();
    float inv = s_inv;
    uint8_t* out = dst + static_cast<size_t>(r) * V_pad;
    for (uint32_t v = t; v < V_pad; v += blockDim.x) {
        out[v] = (v < V) ? encode_fp8_e4m3fn(row[v] * inv) : 0u;
    }
}

__device__ __forceinline__ void merge_top2(
    float& v1, uint32_t& i1, float& v2,
    float ov1, uint32_t oi1, float ov2
) {
    if (oi1 == 0xFFFFFFFFu || oi1 == i1) return;
    if (ov1 > v1 || (ov1 == v1 && oi1 < i1)) {
        v2 = fmaxf(v1, ov2);
        v1 = ov1;
        i1 = oi1;
    } else if (ov1 > v2) {
        v2 = ov1;
    }
}

extern "C" __global__ void smalltide_dspark_logits_argmax_fp8(
    float* __restrict__ pmax, uint32_t* __restrict__ pidx, float* __restrict__ pmax2,
    const float* __restrict__ base,
    const float* __restrict__ fold_b, const uint8_t* __restrict__ fold_fp8,
    const float* __restrict__ fold_scales, const float* __restrict__ latent,
    uint32_t V, uint32_t V_pad, uint32_t R
) {
    __shared__ float s_lat[256];
    __shared__ float s_v1[8], s_v2[8];
    __shared__ uint32_t s_i1[8];
    for (uint32_t i = threadIdx.x; i < R; i += blockDim.x) s_lat[i] = latent[i] * fold_scales[i];
    __syncthreads();

    uint32_t v0 = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
    float y1 = -1e30f, y2 = -1e30f;
    uint32_t bi = 0xFFFFFFFFu;
    if (v0 < V) {
        float a0 = (v0 + 0u < V) ? (base[v0 + 0u] + fold_b[v0 + 0u]) : -1e30f;
        float a1 = (v0 + 1u < V) ? (base[v0 + 1u] + fold_b[v0 + 1u]) : -1e30f;
        float a2 = (v0 + 2u < V) ? (base[v0 + 2u] + fold_b[v0 + 2u]) : -1e30f;
        float a3 = (v0 + 3u < V) ? (base[v0 + 3u] + fold_b[v0 + 3u]) : -1e30f;

        size_t stride4 = static_cast<size_t>(V_pad >> 2);
        const uint32_t* fp = reinterpret_cast<const uint32_t*>(fold_fp8) + (v0 >> 2);
        for (uint32_t r = 0u; r < R; r += 4u) {
            uint32_t w0 = fp[0], w1 = fp[stride4], w2 = fp[2u * stride4], w3 = fp[3u * stride4];
            fp += 4u * stride4;
            float l0 = s_lat[r + 0u], l1 = s_lat[r + 1u], l2 = s_lat[r + 2u], l3 = s_lat[r + 3u];
            float4 d0 = decode_fp8x4(w0);
            a0 = fmaf(l0, d0.x, a0); a1 = fmaf(l0, d0.y, a1); a2 = fmaf(l0, d0.z, a2); a3 = fmaf(l0, d0.w, a3);
            float4 d1 = decode_fp8x4(w1);
            a0 = fmaf(l1, d1.x, a0); a1 = fmaf(l1, d1.y, a1); a2 = fmaf(l1, d1.z, a2); a3 = fmaf(l1, d1.w, a3);
            float4 d2 = decode_fp8x4(w2);
            a0 = fmaf(l2, d2.x, a0); a1 = fmaf(l2, d2.y, a1); a2 = fmaf(l2, d2.z, a2); a3 = fmaf(l2, d2.w, a3);
            float4 d3 = decode_fp8x4(w3);
            a0 = fmaf(l3, d3.x, a0); a1 = fmaf(l3, d3.y, a1); a2 = fmaf(l3, d3.z, a2); a3 = fmaf(l3, d3.w, a3);
        }
        y1 = a0; bi = v0;
        if (v0 + 1u < V) merge_top2(y1, bi, y2, a1, v0 + 1u, -1e30f);
        if (v0 + 2u < V) merge_top2(y1, bi, y2, a2, v0 + 2u, -1e30f);
        if (v0 + 3u < V) merge_top2(y1, bi, y2, a3, v0 + 3u, -1e30f);
    }
    for (int o = 16; o > 0; o >>= 1) {
        float ov1 = __shfl_xor_sync(0xFFFFFFFFu, y1, o);
        uint32_t oi1 = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
        float ov2 = __shfl_xor_sync(0xFFFFFFFFu, y2, o);
        merge_top2(y1, bi, y2, ov1, oi1, ov2);
    }
    uint32_t w = threadIdx.x >> 5;
    if ((threadIdx.x & 31u) == 0u) { s_v1[w] = y1; s_i1[w] = bi; s_v2[w] = y2; }
    __syncthreads();
    if (threadIdx.x == 0u) {
        float bv1 = s_v1[0], bv2 = s_v2[0];
        uint32_t bb = s_i1[0];
        for (uint32_t k = 1u; k < (blockDim.x >> 5); ++k) merge_top2(bv1, bb, bv2, s_v1[k], s_i1[k], s_v2[k]);
        pmax[blockIdx.x] = bv1; pidx[blockIdx.x] = bb; pmax2[blockIdx.x] = bv2;
    }
}

extern "C" __global__ void smalltide_dspark_argmax_final_margin(
    uint32_t* __restrict__ drafts, float* __restrict__ margins, uint32_t step,
    const float* __restrict__ pmax, const uint32_t* __restrict__ pidx, const float* __restrict__ pmax2, uint32_t n
) {
    float bv1 = -1e30f, bv2 = -1e30f;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) merge_top2(bv1, bi, bv2, pmax[i], pidx[i], pmax2[i]);
    for (int o = 16; o > 0; o >>= 1) {
        float ov1 = __shfl_xor_sync(0xFFFFFFFFu, bv1, o);
        uint32_t oi1 = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
        float ov2 = __shfl_xor_sync(0xFFFFFFFFu, bv2, o);
        merge_top2(bv1, bi, bv2, ov1, oi1, ov2);
    }
    __shared__ float sv1[8], sv2[8];
    __shared__ uint32_t si1[8];
    uint32_t w = threadIdx.x >> 5, l = threadIdx.x & 31u;
    if (l == 0u) { sv1[w] = bv1; si1[w] = bi; sv2[w] = bv2; }
    __syncthreads();
    if (w == 0u && l == 0u) {
        bv1 = sv1[0]; bi = si1[0]; bv2 = sv2[0];
        for (uint32_t k = 1u; k < (blockDim.x >> 5); ++k) merge_top2(bv1, bi, bv2, sv1[k], si1[k], sv2[k]);
        drafts[step] = bi;
        margins[step] = bv1 - bv2;
    }
}

extern "C" __global__ void smalltide_dspark_rnn_step(
    float* __restrict__ state, float* __restrict__ latent, const uint16_t* __restrict__ w1,
    const uint32_t* __restrict__ drafts, uint32_t step, uint32_t anchor,
    const __half* __restrict__ w_dyn, const float* __restrict__ frnn_proj,
    const float* __restrict__ hb_proj, const float* __restrict__ rnn_b, uint32_t R
) {
    __shared__ float s_dyn[512];
    uint32_t prev = (step == 0u) ? anchor : drafts[step - 1u];
    for (uint32_t t = threadIdx.x; t < R; t += blockDim.x) {
        s_dyn[t] = state[t];
        s_dyn[R + t] = __uint_as_float(static_cast<uint32_t>(w1[static_cast<size_t>(prev) * R + t]) << 16);
    }
    __syncthreads();
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    uint32_t i = blockIdx.x * 8u + warp;
    if (i >= R) return;
    uint32_t cols = 2u * R;
    const __half* wg = w_dyn + static_cast<size_t>(i) * cols;
    const __half* wc = w_dyn + static_cast<size_t>(R + i) * cols;
    const __half* wo = w_dyn + static_cast<size_t>(2u * R + i) * cols;
    float ag = 0.0f, ac = 0.0f, ao = 0.0f;
    for (uint32_t c = lane * 8u; c < cols; c += 256u) {
        float4 x0 = *reinterpret_cast<const float4*>(s_dyn + c);
        float4 x1 = *reinterpret_cast<const float4*>(s_dyn + c + 4u);
        uint4 ug = *reinterpret_cast<const uint4*>(wg + c);
        uint4 uc = *reinterpret_cast<const uint4*>(wc + c);
        uint4 uo = *reinterpret_cast<const uint4*>(wo + c);
        const __half* hg = reinterpret_cast<const __half*>(&ug);
        const __half* hc = reinterpret_cast<const __half*>(&uc);
        const __half* ho = reinterpret_cast<const __half*>(&uo);
        ag = fmaf(__half2float(hg[0]), x0.x, fmaf(__half2float(hg[1]), x0.y, fmaf(__half2float(hg[2]), x0.z, fmaf(__half2float(hg[3]), x0.w, ag))));
        ag = fmaf(__half2float(hg[4]), x1.x, fmaf(__half2float(hg[5]), x1.y, fmaf(__half2float(hg[6]), x1.z, fmaf(__half2float(hg[7]), x1.w, ag))));
        ac = fmaf(__half2float(hc[0]), x0.x, fmaf(__half2float(hc[1]), x0.y, fmaf(__half2float(hc[2]), x0.z, fmaf(__half2float(hc[3]), x0.w, ac))));
        ac = fmaf(__half2float(hc[4]), x1.x, fmaf(__half2float(hc[5]), x1.y, fmaf(__half2float(hc[6]), x1.z, fmaf(__half2float(hc[7]), x1.w, ac))));
        ao = fmaf(__half2float(ho[0]), x0.x, fmaf(__half2float(ho[1]), x0.y, fmaf(__half2float(ho[2]), x0.z, fmaf(__half2float(ho[3]), x0.w, ao))));
        ao = fmaf(__half2float(ho[4]), x1.x, fmaf(__half2float(ho[5]), x1.y, fmaf(__half2float(ho[6]), x1.z, fmaf(__half2float(ho[7]), x1.w, ao))));
    }
    ag = wave32_sum(ag);
    ac = wave32_sum(ac);
    ao = wave32_sum(ao);
    if (lane == 0u) {
        float g = ag + frnn_proj[i] + hb_proj[i] + rnn_b[i];
        float c = ac + frnn_proj[R + i] + hb_proj[R + i] + rnn_b[R + i];
        float o = ao + frnn_proj[2u * R + i] + hb_proj[2u * R + i] + rnn_b[2u * R + i];
        float gate = 1.0f / (1.0f + __expf(-g));
        latent[i] = tanhf(o);
        state[i] = gate * s_dyn[i] + (1.0f - gate) * tanhf(c);
    }
}

__device__ __forceinline__ void dspark_ctx_store_fp8_impl(
    uint8_t* __restrict__ kc, float* __restrict__ ks, uint8_t* __restrict__ vc, float* __restrict__ vs,
    const float* __restrict__ k, const float* __restrict__ v, uint32_t pos0, uint32_t ring, uint32_t nkv,
    uint32_t v_q4, const uint32_t* __restrict__ page_table
) {
    __shared__ float sk[4], sv[4];
    uint32_t r = blockIdx.x, kvh = blockIdx.y, d = threadIdx.x;
    uint32_t pos = pos0 + r;
    uint32_t slot = kv_phys(page_table, (ring != 0u) ? (pos % ring) : pos);
    size_t src_off = (static_cast<size_t>(r) * nkv + kvh) * 128u + d;
    float kv = k[src_off], vv = v[src_off];
    float mk = wave32_max(fabsf(kv)), mv = wave32_max(fabsf(vv));
    if ((d & 31u) == 0u) { sk[d >> 5] = mk; sv[d >> 5] = mv; }
    __syncthreads();
    float kmax = fmaxf(fmaxf(sk[0], sk[1]), fmaxf(sk[2], sk[3]));
    float ksc = (kmax > 1e-12f) ? (kmax / 448.0f) : 1.0f;
    size_t dst_head = static_cast<size_t>(slot) * nkv + kvh;
    if (d == 0u) ks[dst_head] = ksc;
    kc[dst_head * 128u + d] = encode_fp8_e4m3fn(kv / ksc);
    if (v_q4 != 0u) {
        kv_store_v_q4(vc, vs, dst_head, d, vv);
    } else {
        float vmax = fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[2], sv[3]));
        float vsc = (vmax > 1e-12f) ? (vmax / 448.0f) : 1.0f;
        if (d == 0u) vs[dst_head] = vsc;
        vc[dst_head * 128u + d] = encode_fp8_e4m3fn(vv / vsc);
    }
}

extern "C" __global__ void smalltide_dspark_ctx_store_fp8(
    uint8_t* __restrict__ kc, float* __restrict__ ks, uint8_t* __restrict__ vc, float* __restrict__ vs,
    const float* __restrict__ k, const float* __restrict__ v, uint32_t pos0, uint32_t ring, uint32_t nkv,
    uint32_t v_q4, const uint32_t* __restrict__ page_table
) {
    dspark_ctx_store_fp8_impl(kc, ks, vc, vs, k, v, pos0, ring, nkv, v_q4, page_table);
}

extern "C" __global__ void smalltide_dspark_ctx_store_fp8_posdev(
    uint8_t* __restrict__ kc, float* __restrict__ ks, uint8_t* __restrict__ vc, float* __restrict__ vs,
    const float* __restrict__ k, const float* __restrict__ v, const uint32_t* __restrict__ pos0_dev, uint32_t ring, uint32_t nkv,
    uint32_t v_q4, const uint32_t* __restrict__ page_table
) {
    dspark_ctx_store_fp8_impl(kc, ks, vc, vs, k, v, __ldg(pos0_dev), ring, nkv, v_q4, page_table);
}

extern "C" __global__ void smalltide_dspark_attn_fp8_split(
    float* __restrict__ out, float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    const float* __restrict__ q, const float* __restrict__ kb, const float* __restrict__ vb,
    const uint8_t* __restrict__ kc, const float* __restrict__ ks,
    const uint8_t* __restrict__ vc, const float* __restrict__ vs,
    uint32_t P, uint32_t lo, uint32_t ring, uint32_t nh, uint32_t nkv, uint32_t nblk,
    uint32_t num_splits, float scale, uint32_t v_q4, const uint32_t* __restrict__ page_table
) {
    uint32_t kvh = blockIdx.x, sp = blockIdx.y;
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    uint32_t r = warp;
    uint32_t gqa = nh / nkv;
    uint32_t qh0 = kvh * gqa;
    uint32_t kvd = nkv * 128u;

    float4 qv[3];
    float m[3] = {-1e30f, -1e30f, -1e30f};
    float l[3] = {0.0f, 0.0f, 0.0f};
    float4 o[3] = {make_float4(0, 0, 0, 0), make_float4(0, 0, 0, 0), make_float4(0, 0, 0, 0)};
    #pragma unroll
    for (uint32_t g = 0u; g < 3u; ++g) {
        qv[g] = reinterpret_cast<const float4*>(q + (static_cast<size_t>(r) * nh + qh0 + g) * 128u)[lane];
    }

    uint32_t nctx = (P > lo) ? (P - lo) : 0u;
    uint32_t per = (nctx + num_splits - 1u) / num_splits;
    uint32_t c_start = sp * per;
    uint32_t c_end = min(nctx, c_start + per);

    __shared__ uint32_t s_k8[16][32];
    __shared__ uint32_t s_v8[16][32];
    __shared__ float s_ks[16], s_vs[16];

    uint32_t lt = threadIdx.x >> 4;
    uint32_t lw = threadIdx.x & 15u;
    for (uint32_t j0 = c_start; j0 < c_end; j0 += 16u) {
        uint32_t tlen = min(16u, c_end - j0);
        if (lt < tlen) {
            uint32_t pos = lo + j0 + lt;
            uint32_t slot = kv_phys(page_table, (ring != 0u) ? (pos % ring) : pos);
            size_t head_idx = static_cast<size_t>(slot) * nkv + kvh;
            uint2 kw = reinterpret_cast<const uint2*>(kc + head_idx * 128u)[lw];
            s_k8[lt][lw * 2u + 0u] = kw.x; s_k8[lt][lw * 2u + 1u] = kw.y;
            if (v_q4 != 0u) {
                s_v8[lt][lw] = reinterpret_cast<const uint32_t*>(vc + head_idx * 64u)[lw];
                if (lw < 4u) s_v8[lt][16u + lw] = reinterpret_cast<const uint32_t*>(vs)[head_idx * 4u + lw];
                if (lw == 0u) { s_ks[lt] = ks[head_idx] * scale; s_vs[lt] = 1.0f; }
            } else {
                uint2 vw = reinterpret_cast<const uint2*>(vc + head_idx * 128u)[lw];
                s_v8[lt][lw * 2u + 0u] = vw.x; s_v8[lt][lw * 2u + 1u] = vw.y;
                if (lw == 0u) { s_ks[lt] = ks[head_idx] * scale; s_vs[lt] = vs[head_idx]; }
            }
        }
        __syncthreads();
        for (uint32_t t = 0u; t < tlen; ++t) {
            float4 kv4 = decode_fp8x4(s_k8[t][lane]);
            float4 vv4;
            if (v_q4 != 0u) {
                uint32_t w = s_v8[t][lane >> 1];
                uint32_t v2 = (lane & 1u) ? (w >> 16) : (w & 0xFFFFu);
                uint32_t pku = s_v8[t][16u + (lane >> 3)];
                KvV4Scale pk = *reinterpret_cast<const KvV4Scale*>(&pku);
                float vlo = __half2float(pk.lo), vsc_g = __half2float(pk.sc);
                vv4 = make_float4(
                    fmaf(static_cast<float>(v2 & 0xFu), vsc_g, vlo),
                    fmaf(static_cast<float>((v2 >> 4) & 0xFu), vsc_g, vlo),
                    fmaf(static_cast<float>((v2 >> 8) & 0xFu), vsc_g, vlo),
                    fmaf(static_cast<float>((v2 >> 12) & 0xFu), vsc_g, vlo)
                );
            } else {
                vv4 = decode_fp8x4(s_v8[t][lane]);
            }
            float ksc = s_ks[t], vsc = s_vs[t];
            #pragma unroll
            for (uint32_t g = 0u; g < 3u; ++g) {
                float sc = wave32_sum(qv[g].x * kv4.x + qv[g].y * kv4.y + qv[g].z * kv4.z + qv[g].w * kv4.w) * ksc;
                float mn = fmaxf(m[g], sc);
                float al = __expf(m[g] - mn), pr = __expf(sc - mn);
                l[g] = l[g] * al + pr; m[g] = mn;
                float pv = pr * vsc;
                o[g].x = fmaf(vv4.x, pv, o[g].x * al); o[g].y = fmaf(vv4.y, pv, o[g].y * al);
                o[g].z = fmaf(vv4.z, pv, o[g].z * al); o[g].w = fmaf(vv4.w, pv, o[g].w * al);
            }
        }
        __syncthreads();
    }

    if (sp == num_splits - 1u) {
        for (uint32_t br = 0u; br < nblk; ++br) {
            float4 kv4 = reinterpret_cast<const float4*>(kb + static_cast<size_t>(br) * kvd + kvh * 128u)[lane];
            float4 vv4 = reinterpret_cast<const float4*>(vb + static_cast<size_t>(br) * kvd + kvh * 128u)[lane];
            #pragma unroll
            for (uint32_t g = 0u; g < 3u; ++g) {
                float sc = wave32_sum(qv[g].x * kv4.x + qv[g].y * kv4.y + qv[g].z * kv4.z + qv[g].w * kv4.w) * scale;
                float mn = fmaxf(m[g], sc);
                float al = __expf(m[g] - mn), pr = __expf(sc - mn);
                l[g] = l[g] * al + pr; m[g] = mn;
                o[g].x = fmaf(vv4.x, pr, o[g].x * al); o[g].y = fmaf(vv4.y, pr, o[g].y * al);
                o[g].z = fmaf(vv4.z, pr, o[g].z * al); o[g].w = fmaf(vv4.w, pr, o[g].w * al);
            }
        }
    }

    if (num_splits == 1u) {
        #pragma unroll
        for (uint32_t g = 0u; g < 3u; ++g) {
            float inv = (l[g] > 0.0f) ? (1.0f / l[g]) : 0.0f;
            reinterpret_cast<float4*>(out + (static_cast<size_t>(r) * nh + qh0 + g) * 128u)[lane] =
                make_float4(o[g].x * inv, o[g].y * inv, o[g].z * inv, o[g].w * inv);
        }
    } else {
        #pragma unroll
        for (uint32_t g = 0u; g < 3u; ++g) {
            size_t pidx = (static_cast<size_t>(r) * nh + qh0 + g) * num_splits + sp;
            if (lane == 0u) { part_m[pidx] = m[g]; part_l[pidx] = l[g]; }
            reinterpret_cast<float4*>(part_o + pidx * 128u)[lane] = o[g];
        }
    }
}

extern "C" __global__ void smalltide_dspark_attn_reduce(
    float* __restrict__ out, const float* __restrict__ part_o, const float* __restrict__ part_m,
    const float* __restrict__ part_l, uint32_t nh, uint32_t num_splits
) {
    st_pdl_wait();
    uint32_t qh = blockIdx.x, r = blockIdx.y, lane = threadIdx.x;
    size_t base = (static_cast<size_t>(r) * nh + qh) * num_splits;
    float mb = -1e30f;
    for (uint32_t s = 0u; s < num_splits; ++s) {
        if (part_l[base + s] > 0.0f) mb = fmaxf(mb, part_m[base + s]);
    }
    float lb = 0.0f;
    float4 ob = make_float4(0, 0, 0, 0);
    for (uint32_t s = 0u; s < num_splits; ++s) {
        float ls = part_l[base + s];
        if (ls > 0.0f) {
            float f = __expf(part_m[base + s] - mb);
            lb += ls * f;
            float4 ow = reinterpret_cast<const float4*>(part_o + (base + s) * 128u)[lane];
            ob.x = fmaf(ow.x, f, ob.x); ob.y = fmaf(ow.y, f, ob.y);
            ob.z = fmaf(ow.z, f, ob.z); ob.w = fmaf(ow.w, f, ob.w);
        }
    }
    float inv = (lb > 0.0f) ? (1.0f / lb) : 0.0f;
    reinterpret_cast<float4*>(out + (static_cast<size_t>(r) * nh + qh) * 128u)[lane] =
        make_float4(ob.x * inv, ob.y * inv, ob.z * inv, ob.w * inv);
}

extern "C" __global__ void smalltide_dspark_embed_prep(
    float* __restrict__ res, float* __restrict__ xn, const float* __restrict__ anchor_in,
    const float* __restrict__ embed_norm, const float* __restrict__ mask_embed,
    const float* __restrict__ in_ln, uint32_t D, float eps
) {
    __shared__ float red[32];
    uint32_t r = blockIdx.x, t = threadIdx.x;
    float v[3];
    if (r == 0u) {
        float sq = 0.0f;
        #pragma unroll
        for (uint32_t e = 0u; e < 3u; ++e) {
            uint32_t d = t + e * blockDim.x;
            float x = (d < D) ? anchor_in[d] : 0.0f;
            v[e] = x; sq = fmaf(x, x, sq);
        }
        sq = wave32_sum(sq);
        if ((t & 31u) == 0u) red[t >> 5] = sq;
        __syncthreads();
        if (t < 32u) {
            float s = wave32_sum(red[t]);
            if (t == 0u) red[0] = s;
        }
        __syncthreads();
        float inv0 = rsqrtf(red[0] / static_cast<float>(D) + eps);
        #pragma unroll
        for (uint32_t e = 0u; e < 3u; ++e) {
            uint32_t d = t + e * blockDim.x;
            if (d < D) v[e] = v[e] * inv0 * embed_norm[d];
        }
    } else {
        #pragma unroll
        for (uint32_t e = 0u; e < 3u; ++e) {
            uint32_t d = t + e * blockDim.x;
            v[e] = (d < D) ? mask_embed[d] : 0.0f;
        }
    }
    float sq = 0.0f;
    #pragma unroll
    for (uint32_t e = 0u; e < 3u; ++e) {
        uint32_t d = t + e * blockDim.x;
        if (d < D) { res[static_cast<size_t>(r) * D + d] = v[e]; sq = fmaf(v[e], v[e], sq); }
    }
    sq = wave32_sum(sq);
    if ((t & 31u) == 0u) red[t >> 5] = sq;
    __syncthreads();
    if (t < 32u) {
        float s = wave32_sum(red[t]);
        if (t == 0u) red[0] = s;
    }
    __syncthreads();
    float inv = rsqrtf(red[0] / static_cast<float>(D) + eps);
    #pragma unroll
    for (uint32_t e = 0u; e < 3u; ++e) {
        uint32_t d = t + e * blockDim.x;
        if (d < D) xn[static_cast<size_t>(r) * D + d] = v[e] * inv * in_ln[d];
    }
}

extern "C" __global__ void smalltide_add_rmsnorm_rows(
    float* __restrict__ res, float* __restrict__ xn, const float* __restrict__ tmp,
    const float* __restrict__ w, uint32_t D, float eps
) {
    __shared__ float red[32];
    uint32_t r = blockIdx.x, t = threadIdx.x;
    float v[3];
    float sq = 0.0f;
    #pragma unroll
    for (uint32_t e = 0u; e < 3u; ++e) {
        uint32_t d = t + e * blockDim.x;
        if (d < D) {
            size_t idx = static_cast<size_t>(r) * D + d;
            float s = res[idx] + tmp[idx];
            res[idx] = s; v[e] = s; sq = fmaf(s, s, sq);
        } else { v[e] = 0.0f; }
    }
    sq = wave32_sum(sq);
    if ((t & 31u) == 0u) red[t >> 5] = sq;
    __syncthreads();
    if (t < 32u) {
        float s = wave32_sum(red[t]);
        if (t == 0u) red[0] = s;
    }
    __syncthreads();
    float inv = rsqrtf(red[0] / static_cast<float>(D) + eps);
    #pragma unroll
    for (uint32_t e = 0u; e < 3u; ++e) {
        uint32_t d = t + e * blockDim.x;
        if (d < D) xn[static_cast<size_t>(r) * D + d] = v[e] * inv * w[d];
    }
}

__device__ __forceinline__ void dspark_qk_norm_rope_impl(
    float* __restrict__ q, float* __restrict__ k, const float* __restrict__ qw, const float* __restrict__ kw,
    uint32_t hq, uint32_t hk, uint32_t pos0, float log2_theta, float eps
) {
    __shared__ float red[2];
    uint32_t bx = blockIdx.x, r = blockIdx.y, i = threadIdx.x;
    bool is_q = bx < hq;
    uint32_t h = is_q ? bx : (bx - hq);
    uint32_t nh = is_q ? hq : hk;
    float* p = (is_q ? q : k) + (static_cast<size_t>(r) * nh + h) * 128u;
    const float* w = is_q ? qw : kw;
    float a = p[i], b = p[i + 64u];
    float sq = wave32_sum(a * a + b * b);
    if ((i & 31u) == 0u) red[i >> 5] = sq;
    __syncthreads();
    float inv = rsqrtf((red[0] + red[1]) / 128.0f + eps);
    a = a * inv * w[i];
    b = b * inv * w[i + 64u];
    float inv_freq = exp2f(-log2_theta * (2.0f * static_cast<float>(i)) / 128.0f);
    float ang = static_cast<float>(pos0 + r) * inv_freq;
    float sn, cs;
    sincosf(ang, &sn, &cs);
    p[i] = a * cs - b * sn;
    p[i + 64u] = b * cs + a * sn;
}

extern "C" __global__ void smalltide_dspark_qk_norm_rope(
    float* __restrict__ q, float* __restrict__ k, const float* __restrict__ qw, const float* __restrict__ kw,
    uint32_t hq, uint32_t hk, uint32_t pos0, float log2_theta, float eps
) {
    dspark_qk_norm_rope_impl(q, k, qw, kw, hq, hk, pos0, log2_theta, eps);
}

extern "C" __global__ void smalltide_dspark_qk_norm_rope_posdev(
    float* __restrict__ q, float* __restrict__ k, const float* __restrict__ qw, const float* __restrict__ kw,
    uint32_t hq, uint32_t hk, const uint32_t* __restrict__ pos0_dev, float log2_theta, float eps
) {
    st_pdl_wait();
    dspark_qk_norm_rope_impl(q, k, qw, kw, hq, hk, __ldg(pos0_dev), log2_theta, eps);
}

// ---------------------------------------------------------------------------
// DFlash 2 drafter kernels (5-layer sliding-window GQA-4 + 2-tap grouped conv + exact Top-16)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void dflash2_attn_fp8_split_impl(
    float* __restrict__ out, float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    const float* __restrict__ q, const float* __restrict__ kb, const float* __restrict__ vb,
    const uint8_t* __restrict__ kc, const float* __restrict__ ks,
    const uint8_t* __restrict__ vc, const float* __restrict__ vs,
    uint32_t P, uint32_t lo, uint32_t window, uint32_t ring, uint32_t nh, uint32_t nkv, uint32_t nblk,
    uint32_t num_splits, float scale, uint32_t v_q4, const uint32_t* __restrict__ page_table
) {
    uint32_t qg = blockIdx.x, sp = blockIdx.y;
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    uint32_t r = warp;
    uint32_t qh0 = qg * 4u;
    uint32_t kvh = qh0 / (nh / nkv);
    uint32_t kvd = nkv * 128u;
    uint32_t q_pos = P + r;

    float4 qv[4];
    float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float4 o[4] = {make_float4(0, 0, 0, 0), make_float4(0, 0, 0, 0), make_float4(0, 0, 0, 0), make_float4(0, 0, 0, 0)};
    #pragma unroll
    for (uint32_t g = 0u; g < 4u; ++g) {
        qv[g] = reinterpret_cast<const float4*>(q + (static_cast<size_t>(r) * nh + qh0 + g) * 128u)[lane];
    }

    uint32_t nctx = (P > lo) ? (P - lo) : 0u;
    uint32_t per = (nctx + num_splits - 1u) / num_splits;
    uint32_t c_start = sp * per;
    uint32_t c_end = min(nctx, c_start + per);

    __shared__ uint2 s_kh[16][32];
    __shared__ uint2 s_vh[16][32];
    __shared__ uint32_t s_v8[16][32];
    __shared__ float s_ks[16], s_vs[16];

    uint32_t lt = threadIdx.x >> 4;
    uint32_t lw = threadIdx.x & 15u;
    if (v_q4 == 0u) {
        // Fast FP8 KV path (Qwen4 DFlash2): decode FP8 -> FP16 ONCE cooperatively across 256 threads
        // instead of 8x redundantly across the 8 draft warps!
        for (uint32_t j0 = c_start; j0 < c_end; j0 += 16u) {
            uint32_t tlen = min(16u, c_end - j0);
            if (lt < tlen) {
                uint32_t pos = lo + j0 + lt;
                uint32_t slot = kv_phys(page_table, (ring != 0u) ? (pos % ring) : pos);
                size_t head_idx = static_cast<size_t>(slot) * nkv + kvh;
                uint2 kw = reinterpret_cast<const uint2*>(kc + head_idx * 128u)[lw];
                s_kh[lt][lw * 2u + 0u] = make_uint2(
                    decode_fp8x2_half2_bits(static_cast<uint16_t>(kw.x & 0xFFFFu)),
                    decode_fp8x2_half2_bits(static_cast<uint16_t>(kw.x >> 16)));
                s_kh[lt][lw * 2u + 1u] = make_uint2(
                    decode_fp8x2_half2_bits(static_cast<uint16_t>(kw.y & 0xFFFFu)),
                    decode_fp8x2_half2_bits(static_cast<uint16_t>(kw.y >> 16)));
                uint2 vw = reinterpret_cast<const uint2*>(vc + head_idx * 128u)[lw];
                s_vh[lt][lw * 2u + 0u] = make_uint2(
                    decode_fp8x2_half2_bits(static_cast<uint16_t>(vw.x & 0xFFFFu)),
                    decode_fp8x2_half2_bits(static_cast<uint16_t>(vw.x >> 16)));
                s_vh[lt][lw * 2u + 1u] = make_uint2(
                    decode_fp8x2_half2_bits(static_cast<uint16_t>(vw.y & 0xFFFFu)),
                    decode_fp8x2_half2_bits(static_cast<uint16_t>(vw.y >> 16)));
                if (lw == 0u) { s_ks[lt] = ks[head_idx] * scale; s_vs[lt] = vs[head_idx]; }
            }
            __syncthreads();
            for (uint32_t t = 0u; t < tlen; ++t) {
                uint32_t pos = lo + j0 + t;
                if (pos + window <= q_pos) continue;
                uint2 kh = s_kh[t][lane];
                uint2 vh = s_vh[t][lane];
                float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&kh.x));
                float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&kh.y));
                float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&vh.x));
                float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&vh.y));
                float ksc = s_ks[t], vsc = s_vs[t];
                #pragma unroll
                for (uint32_t g = 0u; g < 4u; ++g) {
                    float sc = wave32_sum(fmaf(qv[g].x, k0.x, fmaf(qv[g].y, k0.y, fmaf(qv[g].z, k1.x, qv[g].w * k1.y)))) * ksc;
                    float mn = fmaxf(m[g], sc);
                    float al = __expf(m[g] - mn), pr = __expf(sc - mn);
                    l[g] = l[g] * al + pr; m[g] = mn;
                    float pv = pr * vsc;
                    o[g].x = fmaf(v0.x, pv, o[g].x * al); o[g].y = fmaf(v0.y, pv, o[g].y * al);
                    o[g].z = fmaf(v1.x, pv, o[g].z * al); o[g].w = fmaf(v1.y, pv, o[g].w * al);
                }
            }
            __syncthreads();
        }
    } else {
        for (uint32_t j0 = c_start; j0 < c_end; j0 += 16u) {
            uint32_t tlen = min(16u, c_end - j0);
            if (lt < tlen) {
                uint32_t pos = lo + j0 + lt;
                uint32_t slot = kv_phys(page_table, (ring != 0u) ? (pos % ring) : pos);
                size_t head_idx = static_cast<size_t>(slot) * nkv + kvh;
                uint2 kw = reinterpret_cast<const uint2*>(kc + head_idx * 128u)[lw];
                s_kh[lt][lw * 2u + 0u] = make_uint2(
                    decode_fp8x2_half2_bits(static_cast<uint16_t>(kw.x & 0xFFFFu)),
                    decode_fp8x2_half2_bits(static_cast<uint16_t>(kw.x >> 16)));
                s_kh[lt][lw * 2u + 1u] = make_uint2(
                    decode_fp8x2_half2_bits(static_cast<uint16_t>(kw.y & 0xFFFFu)),
                    decode_fp8x2_half2_bits(static_cast<uint16_t>(kw.y >> 16)));
                s_v8[lt][lw] = reinterpret_cast<const uint32_t*>(vc + head_idx * 64u)[lw];
                if (lw < 4u) s_v8[lt][16u + lw] = reinterpret_cast<const uint32_t*>(vs)[head_idx * 4u + lw];
                if (lw == 0u) { s_ks[lt] = ks[head_idx] * scale; s_vs[lt] = 1.0f; }
            }
            __syncthreads();
            for (uint32_t t = 0u; t < tlen; ++t) {
                uint32_t pos = lo + j0 + t;
                if (pos + window <= q_pos) continue;
                uint2 kh = s_kh[t][lane];
                float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&kh.x));
                float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&kh.y));
                uint32_t w = s_v8[t][lane >> 1];
                uint32_t v2 = (lane & 1u) ? (w >> 16) : (w & 0xFFFFu);
                uint32_t pku = s_v8[t][16u + (lane >> 3)];
                KvV4Scale pk = *reinterpret_cast<const KvV4Scale*>(&pku);
                float vlo = __half2float(pk.lo), vsc_g = __half2float(pk.sc);
                float4 vv4 = make_float4(
                    fmaf(static_cast<float>(v2 & 0xFu), vsc_g, vlo),
                    fmaf(static_cast<float>((v2 >> 4) & 0xFu), vsc_g, vlo),
                    fmaf(static_cast<float>((v2 >> 8) & 0xFu), vsc_g, vlo),
                    fmaf(static_cast<float>((v2 >> 12) & 0xFu), vsc_g, vlo)
                );
                float ksc = s_ks[t];
                #pragma unroll
                for (uint32_t g = 0u; g < 4u; ++g) {
                    float sc = wave32_sum(fmaf(qv[g].x, k0.x, fmaf(qv[g].y, k0.y, fmaf(qv[g].z, k1.x, qv[g].w * k1.y)))) * ksc;
                    float mn = fmaxf(m[g], sc);
                    float al = __expf(m[g] - mn), pr = __expf(sc - mn);
                    l[g] = l[g] * al + pr; m[g] = mn;
                    o[g].x = fmaf(vv4.x, pr, o[g].x * al); o[g].y = fmaf(vv4.y, pr, o[g].y * al);
                    o[g].z = fmaf(vv4.z, pr, o[g].z * al); o[g].w = fmaf(vv4.w, pr, o[g].w * al);
                }
            }
            __syncthreads();
        }
    }

    if (sp == num_splits - 1u) {
        for (uint32_t br = 0u; br < nblk; ++br) {
            float4 kv4 = reinterpret_cast<const float4*>(kb + static_cast<size_t>(br) * kvd + kvh * 128u)[lane];
            float4 vv4 = reinterpret_cast<const float4*>(vb + static_cast<size_t>(br) * kvd + kvh * 128u)[lane];
            #pragma unroll
            for (uint32_t g = 0u; g < 4u; ++g) {
                float sc = wave32_sum(qv[g].x * kv4.x + qv[g].y * kv4.y + qv[g].z * kv4.z + qv[g].w * kv4.w) * scale;
                float mn = fmaxf(m[g], sc);
                float al = __expf(m[g] - mn), pr = __expf(sc - mn);
                l[g] = l[g] * al + pr; m[g] = mn;
                o[g].x = fmaf(vv4.x, pr, o[g].x * al); o[g].y = fmaf(vv4.y, pr, o[g].y * al);
                o[g].z = fmaf(vv4.z, pr, o[g].z * al); o[g].w = fmaf(vv4.w, pr, o[g].w * al);
            }
        }
    }

    if (num_splits == 1u) {
        #pragma unroll
        for (uint32_t g = 0u; g < 4u; ++g) {
            float inv = (l[g] > 0.0f) ? (1.0f / l[g]) : 0.0f;
            reinterpret_cast<float4*>(out + (static_cast<size_t>(r) * nh + qh0 + g) * 128u)[lane] =
                make_float4(o[g].x * inv, o[g].y * inv, o[g].z * inv, o[g].w * inv);
        }
    } else {
        #pragma unroll
        for (uint32_t g = 0u; g < 4u; ++g) {
            size_t pidx = (static_cast<size_t>(r) * nh + qh0 + g) * num_splits + sp;
            if (lane == 0u) { part_m[pidx] = m[g]; part_l[pidx] = l[g]; }
            reinterpret_cast<float4*>(part_o + pidx * 128u)[lane] = o[g];
        }
    }
}

extern "C" __global__ void smalltide_dflash2_attn_fp8_split(
    float* __restrict__ out, float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    const float* __restrict__ q, const float* __restrict__ kb, const float* __restrict__ vb,
    const uint8_t* __restrict__ kc, const float* __restrict__ ks,
    const uint8_t* __restrict__ vc, const float* __restrict__ vs,
    uint32_t P, uint32_t lo, uint32_t window, uint32_t ring, uint32_t nh, uint32_t nkv, uint32_t nblk,
    uint32_t num_splits, float scale, uint32_t v_q4, const uint32_t* __restrict__ page_table
) {
    dflash2_attn_fp8_split_impl(out, part_o, part_m, part_l, q, kb, vb, kc, ks, vc, vs, P, lo, window, ring, nh, nkv, nblk, num_splits, scale, v_q4, page_table);
}

extern "C" __global__ void smalltide_dflash2_attn_fp8_split_posdev(
    float* __restrict__ out, float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    const float* __restrict__ q, const float* __restrict__ kb, const float* __restrict__ vb,
    const uint8_t* __restrict__ kc, const float* __restrict__ ks,
    const uint8_t* __restrict__ vc, const float* __restrict__ vs,
    const uint32_t* __restrict__ pos0_dev, uint32_t window, uint32_t ring, uint32_t nh, uint32_t nkv, uint32_t nblk,
    uint32_t num_splits, float scale, uint32_t v_q4, const uint32_t* __restrict__ page_table
) {
    st_pdl_wait();
    uint32_t P = __ldg(pos0_dev);
    uint32_t wm1 = (window > 0u) ? (window - 1u) : 0u;
    uint32_t lo = (P > wm1) ? (P - wm1) : 0u;
    dflash2_attn_fp8_split_impl(out, part_o, part_m, part_l, q, kb, vb, kc, ks, vc, vs, P, lo, window, ring, nh, nkv, nblk, num_splits, scale, v_q4, page_table);
}

extern "C" __global__ void smalltide_dflash2_conv_prepare(
    float* __restrict__ out, const float* __restrict__ x, const float* __restrict__ coeff,
    const float* __restrict__ base, uint32_t D, uint32_t group_size
) {
    st_pdl_wait();
    uint32_t r = blockIdx.x;
    uint32_t r_in_blk = r & 7u;
    uint32_t G = D / group_size;
    const float* c_row = coeff + static_cast<size_t>(r) * 4u * G;
    const float* x_cur = x + static_cast<size_t>(r) * D;
    const float* x_prev = (r_in_blk > 0u) ? (x + static_cast<size_t>(r - 1u) * D) : nullptr;
    float* o_row = out + static_cast<size_t>(r) * D;
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        uint32_t g = d / group_size;
        float k0 = base[d] + c_row[g];
        float v = k0 * x_cur[d];
        if (r_in_blk > 0u) {
            float k1 = base[D + d] + c_row[G + g];
            v = fmaf(k1, x_prev[d], v);
        }
        o_row[d] = v;
    }
}

// Covers D <= 4 * blockDim.x (D = 4096 at 1024 threads); elements past D are skipped.
extern "C" __global__ void smalltide_dflash2_conv_finish_add_rmsnorm(
    float* __restrict__ res, float* __restrict__ xn, const float* __restrict__ tmp,
    const float* __restrict__ coeff, const float* __restrict__ base, const float* __restrict__ w,
    uint32_t D, uint32_t group_size, float eps
) {
    st_pdl_wait();
    __shared__ float red[32];
    uint32_t r = blockIdx.x, t = threadIdx.x;
    uint32_t r_in_blk = r & 7u;
    uint32_t G = D / group_size;
    const float* c_row = coeff + static_cast<size_t>(r) * 4u * G;
    const float* t_cur = tmp + static_cast<size_t>(r) * D;
    const float* t_prev = (r_in_blk > 0u) ? (tmp + static_cast<size_t>(r - 1u) * D) : nullptr;
    float v[4];
    float sq = 0.0f;
    #pragma unroll
    for (uint32_t e = 0u; e < 4u; ++e) {
        uint32_t d = t + e * blockDim.x;
        if (d < D) {
            uint32_t g = d / group_size;
            float k0 = base[2u * D + d] + c_row[2u * G + g];
            float cv = k0 * t_cur[d];
            if (r_in_blk > 0u) {
                float k1 = base[3u * D + d] + c_row[3u * G + g];
                cv = fmaf(k1, t_prev[d], cv);
            }
            size_t idx = static_cast<size_t>(r) * D + d;
            float s = res[idx] + cv;
            res[idx] = s; v[e] = s; sq = fmaf(s, s, sq);
        } else { v[e] = 0.0f; }
    }
    sq = wave32_sum(sq);
    if ((t & 31u) == 0u) red[t >> 5] = sq;
    __syncthreads();
    if (t < 32u) {
        float s = wave32_sum(red[t]);
        if (t == 0u) red[0] = s;
    }
    __syncthreads();
    float inv = rsqrtf(red[0] / static_cast<float>(D) + eps);
    #pragma unroll
    for (uint32_t e = 0u; e < 4u; ++e) {
        uint32_t d = t + e * blockDim.x;
        if (d < D) xn[static_cast<size_t>(r) * D + d] = v[e] * inv * w[d];
    }
}

__device__ __forceinline__ bool topk_better(float v1, uint32_t i1, float v2, uint32_t i2) {
    return (v1 > v2) || (v1 == v2 && i1 < i2);
}

extern "C" __global__ void smalltide_topk16_rows_part(
    float* __restrict__ part_val, uint32_t* __restrict__ part_idx,
    const float* __restrict__ x, uint32_t n, uint32_t num_blocks
) {
    __shared__ float sv[8];
    __shared__ uint32_t si[8];
    uint32_t bx = blockIdx.x, row = blockIdx.y, t = threadIdx.x;
    uint32_t lane = t & 31u, wid = t >> 5;
    const float* xr = x + static_cast<size_t>(row) * n;
    uint32_t base_col = bx * 4096u;

    float v[16];
    uint32_t id[16];
    #pragma unroll
    for (uint32_t e = 0u; e < 16u; ++e) {
        uint32_t col = base_col + e * 256u + t;
        if (col < n) { v[e] = xr[col]; id[e] = col; }
        else { v[e] = -1e38f; id[e] = 0xFFFFFFFFu; }
    }

    size_t out_base = (static_cast<size_t>(row) * num_blocks + bx) * 16u;
    for (uint32_t k = 0u; k < 16u; ++k) {
        float bv = -1e38f;
        uint32_t bi = 0xFFFFFFFFu;
        #pragma unroll
        for (uint32_t e = 0u; e < 16u; ++e) {
            if (topk_better(v[e], id[e], bv, bi)) { bv = v[e]; bi = id[e]; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (topk_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) { sv[wid] = bv; si[wid] = bi; }
        __syncthreads();
        if (wid == 0u) {
            bv = (lane < 8u) ? sv[lane] : -1e38f;
            bi = (lane < 8u) ? si[lane] : 0xFFFFFFFFu;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (topk_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0u) {
                sv[0] = bv; si[0] = bi;
                part_val[out_base + k] = bv;
                part_idx[out_base + k] = bi;
            }
        }
        __syncthreads();
        uint32_t win = si[0];
        #pragma unroll
        for (uint32_t e = 0u; e < 16u; ++e) {
            if (id[e] == win) { v[e] = -1e38f; id[e] = 0xFFFFFFFFu; }
        }
        __syncthreads();
    }
}

extern "C" __global__ void smalltide_topk16_rows_reduce(
    float* __restrict__ out_val, uint32_t* __restrict__ out_idx,
    const float* __restrict__ part_val, const uint32_t* __restrict__ part_idx,
    uint32_t num_blocks
) {
    __shared__ float sv[8];
    __shared__ uint32_t si[8];
    uint32_t row = blockIdx.x, t = threadIdx.x;
    uint32_t lane = t & 31u, wid = t >> 5;
    uint32_t total = num_blocks * 16u;
    size_t in_base = static_cast<size_t>(row) * total;

    float v[8];
    uint32_t id[8];
    #pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        uint32_t j = e * 256u + t;
        if (j < total) { v[e] = part_val[in_base + j]; id[e] = part_idx[in_base + j]; }
        else { v[e] = -1e38f; id[e] = 0xFFFFFFFFu; }
    }

    size_t out_base = static_cast<size_t>(row) * 16u;
    for (uint32_t k = 0u; k < 16u; ++k) {
        float bv = -1e38f;
        uint32_t bi = 0xFFFFFFFFu;
        #pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            if (topk_better(v[e], id[e], bv, bi)) { bv = v[e]; bi = id[e]; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (topk_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) { sv[wid] = bv; si[wid] = bi; }
        __syncthreads();
        if (wid == 0u) {
            bv = (lane < 8u) ? sv[lane] : -1e38f;
            bi = (lane < 8u) ? si[lane] : 0xFFFFFFFFu;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (topk_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0u) {
                sv[0] = bv; si[0] = bi;
                out_val[out_base + k] = bv;
                out_idx[out_base + k] = bi;
            }
        }
        __syncthreads();
        uint32_t win = si[0];
        #pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            if (id[e] == win) { v[e] = -1e38f; id[e] = 0xFFFFFFFFu; }
        }
        __syncthreads();
    }
}

// ===========================================================================
// Wave 5B: Batched DFlash2 kernels (B <= 8 lanes, m_width <= 8, STACK:0!)
// ===========================================================================

// Grid: (m_width, batch_size, 1), Block: 256.
// Row b*m_width+0 gets anchors[b*D..]; rows b*m_width+1..m_width get mask_emb[0..D].
extern "C" __global__ void smalltide_dflash2_fill_input_batch(
    float* __restrict__ res,
    const float* __restrict__ anchors,
    const float* __restrict__ mask_emb,
    uint32_t m_width,
    uint32_t D
) {
    uint32_t r_in_blk = blockIdx.x;
    uint32_t b = blockIdx.y;
    const float* src = (r_in_blk == 0u)
        ? (anchors + static_cast<size_t>(b) * D)
        : mask_emb;
    float* dst = res + static_cast<size_t>(b * m_width + r_in_blk) * D;
    uint32_t d4_n = D >> 2;
    const float4* s4 = reinterpret_cast<const float4*>(src);
    float4* d4 = reinterpret_cast<float4*>(dst);
    for (uint32_t i = threadIdx.x; i < d4_n; i += blockDim.x) {
        d4[i] = s4[i];
    }
}

// Grid: (m_width, batch_size, 1), Block: 256.
extern "C" __global__ void smalltide_dflash2_conv_prepare_batch(
    float* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ coeff,
    const float* __restrict__ base,
    uint32_t D,
    uint32_t group_size,
    uint32_t m_width
) {
    uint32_t r_in_blk = blockIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t r = b * m_width + r_in_blk;
    uint32_t G = D / group_size;
    const float* c_row = coeff + static_cast<size_t>(r) * 4u * G;
    const float* x_cur = x + static_cast<size_t>(r) * D;
    const float* x_prev = (r_in_blk > 0u) ? (x + static_cast<size_t>(r - 1u) * D) : nullptr;
    float* o_row = out + static_cast<size_t>(r) * D;
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        uint32_t g = d / group_size;
        float k0 = base[d] + c_row[g];
        float v = k0 * x_cur[d];
        if (r_in_blk > 0u) {
            float k1 = base[D + d] + c_row[G + g];
            v = fmaf(k1, x_prev[d], v);
        }
        o_row[d] = v;
    }
}

// Grid: (m_width, batch_size, 1), Block: 1024.
extern "C" __global__ void smalltide_dflash2_conv_finish_add_rmsnorm_batch(
    float* __restrict__ res,
    float* __restrict__ xn,
    const float* __restrict__ tmp,
    const float* __restrict__ coeff,
    const float* __restrict__ base,
    const float* __restrict__ w,
    uint32_t D,
    uint32_t group_size,
    uint32_t m_width,
    float eps
) {
    __shared__ float red[32];
    uint32_t r_in_blk = blockIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t r = b * m_width + r_in_blk;
    uint32_t t = threadIdx.x;
    uint32_t G = D / group_size;
    const float* c_row = coeff + static_cast<size_t>(r) * 4u * G;
    const float* t_cur = tmp + static_cast<size_t>(r) * D;
    const float* t_prev = (r_in_blk > 0u) ? (tmp + static_cast<size_t>(r - 1u) * D) : nullptr;
    float v[4];
    float sq = 0.0f;
    #pragma unroll
    for (uint32_t e = 0u; e < 4u; ++e) {
        uint32_t d = t + e * blockDim.x;
        if (d < D) {
            uint32_t g = d / group_size;
            float k0 = base[2u * D + d] + c_row[2u * G + g];
            float cv = k0 * t_cur[d];
            if (r_in_blk > 0u) {
                float k1 = base[3u * D + d] + c_row[3u * G + g];
                cv = fmaf(k1, t_prev[d], cv);
            }
            size_t idx = static_cast<size_t>(r) * D + d;
            float s = res[idx] + cv;
            res[idx] = s; v[e] = s; sq = fmaf(s, s, sq);
        } else { v[e] = 0.0f; }
    }
    sq = wave32_sum(sq);
    if ((t & 31u) == 0u) red[t >> 5] = sq;
    __syncthreads();
    if (t < 32u) {
        float s = wave32_sum(red[t]);
        if (t == 0u) red[0] = s;
    }
    __syncthreads();
    float inv = rsqrtf(red[0] / static_cast<float>(D) + eps);
    #pragma unroll
    for (uint32_t e = 0u; e < 4u; ++e) {
        uint32_t d = t + e * blockDim.x;
        if (d < D) xn[static_cast<size_t>(r) * D + d] = v[e] * inv * w[d];
    }
}

// Grid: (hq + hk, m_width, batch_size), Block: 64.
__device__ __forceinline__ void dspark_qk_norm_rope_batch_impl(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ qw,
    const float* __restrict__ kw,
    uint32_t hq,
    uint32_t hk,
    uint32_t pos0,
    uint32_t m_width,
    float log2_theta,
    float eps
) {
    __shared__ float red[2];
    uint32_t bx = blockIdx.x, r_in_blk = blockIdx.y, b_idx = blockIdx.z, i = threadIdx.x;
    uint32_t r = b_idx * m_width + r_in_blk;
    bool is_q = bx < hq;
    uint32_t h = is_q ? bx : (bx - hq);
    uint32_t nh = is_q ? hq : hk;
    float* p = (is_q ? q : k) + (static_cast<size_t>(r) * nh + h) * 128u;
    const float* w = is_q ? qw : kw;
    float a = p[i], b = p[i + 64u];
    float sq = wave32_sum(a * a + b * b);
    if ((i & 31u) == 0u) red[i >> 5] = sq;
    __syncthreads();
    float inv = rsqrtf((red[0] + red[1]) / 128.0f + eps);
    a = a * inv * w[i];
    b = b * inv * w[i + 64u];
    float inv_freq = exp2f(-log2_theta * (2.0f * static_cast<float>(i)) / 128.0f);
    float ang = static_cast<float>(pos0 + r_in_blk) * inv_freq;
    float sn, cs;
    __sincosf(ang, &sn, &cs);
    p[i] = a * cs - b * sn;
    p[i + 64u] = b * cs + a * sn;
}

extern "C" __global__ void smalltide_dspark_qk_norm_rope_batch(
    float* __restrict__ q, float* __restrict__ k, const float* __restrict__ qw, const float* __restrict__ kw,
    uint32_t hq, uint32_t hk, NcU32Batch8 pos_list, uint32_t m_width, float log2_theta, float eps
) {
    dspark_qk_norm_rope_batch_impl(q, k, qw, kw, hq, hk, nc_u32_batch8_at(pos_list, blockIdx.z), m_width, log2_theta, eps);
}

extern "C" __global__ void smalltide_dspark_qk_norm_rope_batch_posdev(
    float* __restrict__ q, float* __restrict__ k, const float* __restrict__ qw, const float* __restrict__ kw,
    uint32_t hq, uint32_t hk, const uint32_t* __restrict__ pos_dev, uint32_t m_width, float log2_theta, float eps
) {
    dspark_qk_norm_rope_batch_impl(q, k, qw, kw, hq, hk, __ldg(pos_dev + blockIdx.z), m_width, log2_theta, eps);
}

// Grid: (nh / 4, num_splits, batch_size), Block: 256 (8 warps).
// Batched sliding-window GQA-4 FP8 KV attention across B <= 8 lanes with per-lane pos & KV rings.
__device__ __forceinline__ void dflash2_attn_fp8_batch_split_impl(
    float* __restrict__ out,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const float* __restrict__ q,
    const float* __restrict__ kb,
    const float* __restrict__ vb,
    NcPtrBatch8 kc_ptrs,
    NcPtrBatch8 ks_ptrs,
    NcPtrBatch8 vc_ptrs,
    NcPtrBatch8 vs_ptrs,
    uint32_t P,
    uint32_t m_width,
    uint32_t batch_size,
    uint32_t window,
    uint32_t ring,
    uint32_t nh,
    uint32_t nkv,
    uint32_t num_splits,
    float scale
) {
    uint32_t qg = blockIdx.x, sp = blockIdx.y, b = blockIdx.z;
    if (b >= batch_size) return;
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    uint32_t r_in_blk = warp;
    bool active = (r_in_blk < m_width);
    uint32_t row_base = b * m_width;
    uint32_t r = row_base + r_in_blk;
    uint32_t qh0 = qg * 4u;
    uint32_t kvh = qh0 / (nh / nkv);
    uint32_t kvd = nkv * 128u;
    uint32_t lo = (P >= window) ? (P - window) : 0u;
    uint32_t q_pos = P + r_in_blk;

    const uint8_t* kc = reinterpret_cast<const uint8_t*>(nc_ptr_batch8_at(kc_ptrs, b));
    const float* ks = reinterpret_cast<const float*>(nc_ptr_batch8_at(ks_ptrs, b));
    const uint8_t* vc = reinterpret_cast<const uint8_t*>(nc_ptr_batch8_at(vc_ptrs, b));
    const float* vs = reinterpret_cast<const float*>(nc_ptr_batch8_at(vs_ptrs, b));

    float4 qv[4];
    float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float4 o[4] = {make_float4(0, 0, 0, 0), make_float4(0, 0, 0, 0), make_float4(0, 0, 0, 0), make_float4(0, 0, 0, 0)};
    if (active) {
        #pragma unroll
        for (uint32_t g = 0u; g < 4u; ++g) {
            qv[g] = reinterpret_cast<const float4*>(q + (static_cast<size_t>(r) * nh + qh0 + g) * 128u)[lane];
        }
    }

    uint32_t nctx = (P > lo) ? (P - lo) : 0u;
    uint32_t per = (nctx + num_splits - 1u) / num_splits;
    uint32_t c_start = sp * per;
    uint32_t c_end = min(nctx, c_start + per);

    __shared__ uint2 s_kh[16][32];
    __shared__ uint2 s_vh[16][32];
    __shared__ float s_ks[16], s_vs[16];

    uint32_t lt = threadIdx.x >> 4;
    uint32_t lw = threadIdx.x & 15u;
    for (uint32_t j0 = c_start; j0 < c_end; j0 += 16u) {
        uint32_t tlen = min(16u, c_end - j0);
        if (lt < tlen) {
            uint32_t pos = lo + j0 + lt;
            uint32_t slot = (ring != 0u) ? (pos % ring) : pos;
            size_t head_idx = static_cast<size_t>(slot) * nkv + kvh;
            uint2 kw = reinterpret_cast<const uint2*>(kc + head_idx * 128u)[lw];
            s_kh[lt][lw * 2u + 0u] = make_uint2(
                decode_fp8x2_half2_bits(static_cast<uint16_t>(kw.x & 0xFFFFu)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(kw.x >> 16)));
            s_kh[lt][lw * 2u + 1u] = make_uint2(
                decode_fp8x2_half2_bits(static_cast<uint16_t>(kw.y & 0xFFFFu)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(kw.y >> 16)));
            uint2 vw = reinterpret_cast<const uint2*>(vc + head_idx * 128u)[lw];
            s_vh[lt][lw * 2u + 0u] = make_uint2(
                decode_fp8x2_half2_bits(static_cast<uint16_t>(vw.x & 0xFFFFu)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(vw.x >> 16)));
            s_vh[lt][lw * 2u + 1u] = make_uint2(
                decode_fp8x2_half2_bits(static_cast<uint16_t>(vw.y & 0xFFFFu)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(vw.y >> 16)));
            if (lw == 0u) { s_ks[lt] = ks[head_idx] * scale; s_vs[lt] = vs[head_idx]; }
        }
        __syncthreads();
        if (active) {
            for (uint32_t t = 0u; t < tlen; ++t) {
                uint32_t pos = lo + j0 + t;
                if (pos + window <= q_pos) continue;
                uint2 kh = s_kh[t][lane];
                uint2 vh = s_vh[t][lane];
                float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&kh.x));
                float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&kh.y));
                float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&vh.x));
                float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&vh.y));
                float ksc = s_ks[t], vsc = s_vs[t];
                #pragma unroll
                for (uint32_t g = 0u; g < 4u; ++g) {
                    float sc = wave32_sum(fmaf(qv[g].x, k0.x, fmaf(qv[g].y, k0.y, fmaf(qv[g].z, k1.x, qv[g].w * k1.y)))) * ksc;
                    float mn = fmaxf(m[g], sc);
                    float al = __expf(m[g] - mn), pr = __expf(sc - mn);
                    l[g] = l[g] * al + pr; m[g] = mn;
                    float pv = pr * vsc;
                    o[g].x = fmaf(v0.x, pv, o[g].x * al); o[g].y = fmaf(v0.y, pv, o[g].y * al);
                    o[g].z = fmaf(v1.x, pv, o[g].z * al); o[g].w = fmaf(v1.y, pv, o[g].w * al);
                }
            }
        }
        __syncthreads();
    }

    if (active && sp == num_splits - 1u) {
        for (uint32_t br = 0u; br < m_width; ++br) {
            float4 kv4 = reinterpret_cast<const float4*>(kb + static_cast<size_t>(row_base + br) * kvd + kvh * 128u)[lane];
            float4 vv4 = reinterpret_cast<const float4*>(vb + static_cast<size_t>(row_base + br) * kvd + kvh * 128u)[lane];
            #pragma unroll
            for (uint32_t g = 0u; g < 4u; ++g) {
                float sc = wave32_sum(qv[g].x * kv4.x + qv[g].y * kv4.y + qv[g].z * kv4.z + qv[g].w * kv4.w) * scale;
                float mn = fmaxf(m[g], sc);
                float al = __expf(m[g] - mn), pr = __expf(sc - mn);
                l[g] = l[g] * al + pr; m[g] = mn;
                o[g].x = fmaf(vv4.x, pr, o[g].x * al); o[g].y = fmaf(vv4.y, pr, o[g].y * al);
                o[g].z = fmaf(vv4.z, pr, o[g].z * al); o[g].w = fmaf(vv4.w, pr, o[g].w * al);
            }
        }
    }

    if (!active) return;
    if (num_splits == 1u) {
        #pragma unroll
        for (uint32_t g = 0u; g < 4u; ++g) {
            float inv = (l[g] > 0.0f) ? (1.0f / l[g]) : 0.0f;
            reinterpret_cast<float4*>(out + (static_cast<size_t>(r) * nh + qh0 + g) * 128u)[lane] =
                make_float4(o[g].x * inv, o[g].y * inv, o[g].z * inv, o[g].w * inv);
        }
    } else {
        #pragma unroll
        for (uint32_t g = 0u; g < 4u; ++g) {
            size_t pidx = (static_cast<size_t>(r) * nh + qh0 + g) * num_splits + sp;
            if (lane == 0u) { part_m[pidx] = m[g]; part_l[pidx] = l[g]; }
            reinterpret_cast<float4*>(part_o + pidx * 128u)[lane] = o[g];
        }
    }
}

extern "C" __global__ void smalltide_dflash2_attn_fp8_batch_split(
    float* __restrict__ out, float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    const float* __restrict__ q, const float* __restrict__ kb, const float* __restrict__ vb,
    NcPtrBatch8 kc_ptrs, NcPtrBatch8 ks_ptrs, NcPtrBatch8 vc_ptrs, NcPtrBatch8 vs_ptrs,
    NcU32Batch8 pos_list, uint32_t m_width, uint32_t batch_size, uint32_t window, uint32_t ring,
    uint32_t nh, uint32_t nkv, uint32_t num_splits, float scale
) {
    uint32_t b = blockIdx.z;
    uint32_t P = (b < batch_size) ? nc_u32_batch8_at(pos_list, b) : 0u;
    dflash2_attn_fp8_batch_split_impl(out, part_o, part_m, part_l, q, kb, vb, kc_ptrs, ks_ptrs, vc_ptrs, vs_ptrs, P, m_width, batch_size, window, ring, nh, nkv, num_splits, scale);
}

extern "C" __global__ void smalltide_dflash2_attn_fp8_batch_split_posdev(
    float* __restrict__ out, float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    const float* __restrict__ q, const float* __restrict__ kb, const float* __restrict__ vb,
    NcPtrBatch8 kc_ptrs, NcPtrBatch8 ks_ptrs, NcPtrBatch8 vc_ptrs, NcPtrBatch8 vs_ptrs,
    const uint32_t* __restrict__ pos_dev, uint32_t m_width, uint32_t batch_size, uint32_t window, uint32_t ring,
    uint32_t nh, uint32_t nkv, uint32_t num_splits, float scale
) {
    uint32_t b = blockIdx.z;
    uint32_t P = (b < batch_size) ? __ldg(pos_dev + b) : 0u;
    dflash2_attn_fp8_batch_split_impl(out, part_o, part_m, part_l, q, kb, vb, kc_ptrs, ks_ptrs, vc_ptrs, vs_ptrs, P, m_width, batch_size, window, ring, nh, nkv, num_splits, scale);
}

// Fused batched K RMSNorm+RoPE + FP8 KV ring store for commit_context_batch!
// Grid: (m_width, nkv, batch_size), Block: 128. Skips rows r >= keep_list[b].
__device__ __forceinline__ void dspark_head_norm_rope_ctx_store_fp8_batch_impl(
    NcPtrBatch8 kc_ptrs,
    NcPtrBatch8 ks_ptrs,
    NcPtrBatch8 vc_ptrs,
    NcPtrBatch8 vs_ptrs,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ knorm,
    uint32_t nkv,
    uint32_t pos0,
    uint32_t keep,
    uint32_t m_width,
    uint32_t batch_size,
    uint32_t ring,
    float log2_theta,
    float eps,
    const uint32_t* __restrict__ layout_ptr
) {
    uint32_t r_in_blk = blockIdx.x;
    uint32_t kvh = blockIdx.y;
    uint32_t b = blockIdx.z;
    if (b >= batch_size) return;
    if (r_in_blk >= keep) return;
    uint32_t pos = pos0 + r_in_blk;
    uint32_t slot = (ring != 0u) ? (pos % ring) : pos;

    uint32_t d = threadIdx.x;
    uint32_t r_flat = ((layout_ptr != nullptr) ? layout_ptr[8u + b] : (b * m_width)) + r_in_blk;
    size_t src_base = (static_cast<size_t>(r_flat) * nkv + kvh) * 128u;
    __shared__ float s_k[128];
    __shared__ float s_red[4];
    __shared__ float s_mv[4];

    float kv = k[src_base + d];
    float vv = v[src_base + d];
    float sq = wave32_sum(kv * kv);
    float mv = wave32_max(fabsf(vv));
    if ((d & 31u) == 0u) {
        s_red[d >> 5] = sq;
        s_mv[d >> 5] = mv;
    }
    __syncthreads();
    float inv = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + eps);
    s_k[d] = kv * inv * knorm[d];
    __syncthreads();

    float kr;
    if (d < 64u) {
        float inv_freq = exp2f(-log2_theta * (2.0f * static_cast<float>(d)) / 128.0f);
        float sn, cs;
        __sincosf(static_cast<float>(pos) * inv_freq, &sn, &cs);
        float a = s_k[d], c = s_k[d + 64u];
        kr = a * cs - c * sn;
    } else {
        uint32_t i = d - 64u;
        float inv_freq = exp2f(-log2_theta * (2.0f * static_cast<float>(i)) / 128.0f);
        float sn, cs;
        __sincosf(static_cast<float>(pos) * inv_freq, &sn, &cs);
        float a = s_k[i], c = s_k[d];
        kr = c * cs + a * sn;
    }
    float mk = wave32_max(fabsf(kr));
    if ((d & 31u) == 0u) s_red[d >> 5] = mk;
    __syncthreads();
    float kmax = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
    float vmax = fmaxf(fmaxf(s_mv[0], s_mv[1]), fmaxf(s_mv[2], s_mv[3]));
    float ksc = (kmax > 1e-12f) ? (kmax / 448.0f) : 1.0f;
    float vsc = (vmax > 1e-12f) ? (vmax / 448.0f) : 1.0f;

    uint8_t* kc = reinterpret_cast<uint8_t*>(nc_ptr_batch8_at(kc_ptrs, b));
    float* ks = reinterpret_cast<float*>(nc_ptr_batch8_at(ks_ptrs, b));
    uint8_t* vc = reinterpret_cast<uint8_t*>(nc_ptr_batch8_at(vc_ptrs, b));
    float* vs = reinterpret_cast<float*>(nc_ptr_batch8_at(vs_ptrs, b));
    size_t dst_head = static_cast<size_t>(slot) * nkv + kvh;
    if (d == 0u) {
        ks[dst_head] = ksc;
        vs[dst_head] = vsc;
    }
    kc[dst_head * 128u + d] = encode_fp8_e4m3fn(kr / ksc);
    vc[dst_head * 128u + d] = encode_fp8_e4m3fn(vv / vsc);
}

extern "C" __global__ void smalltide_dspark_head_norm_rope_ctx_store_fp8_batch(
    NcPtrBatch8 kc_ptrs, NcPtrBatch8 ks_ptrs, NcPtrBatch8 vc_ptrs, NcPtrBatch8 vs_ptrs,
    const float* __restrict__ k, const float* __restrict__ v, const float* __restrict__ knorm,
    uint32_t nkv, NcU32Batch8 pos0_list, NcU32Batch8 keep_list, uint32_t m_width, uint32_t batch_size,
    uint32_t ring, float log2_theta, float eps, const uint32_t* __restrict__ layout_ptr
) {
    uint32_t b = blockIdx.z;
    uint32_t pos0 = (b < batch_size) ? nc_u32_batch8_at(pos0_list, b) : 0u;
    uint32_t keep = (b < batch_size) ? nc_u32_batch8_at(keep_list, b) : 0u;
    dspark_head_norm_rope_ctx_store_fp8_batch_impl(kc_ptrs, ks_ptrs, vc_ptrs, vs_ptrs, k, v, knorm, nkv, pos0, keep, m_width, batch_size, ring, log2_theta, eps, layout_ptr);
}

extern "C" __global__ void smalltide_dspark_head_norm_rope_ctx_store_fp8_batch_posdev(
    NcPtrBatch8 kc_ptrs, NcPtrBatch8 ks_ptrs, NcPtrBatch8 vc_ptrs, NcPtrBatch8 vs_ptrs,
    const float* __restrict__ k, const float* __restrict__ v, const float* __restrict__ knorm,
    uint32_t nkv, const uint32_t* __restrict__ pos_keep_dev, uint32_t m_width, uint32_t batch_size,
    uint32_t ring, float log2_theta, float eps, const uint32_t* __restrict__ layout_ptr
) {
    uint32_t b = blockIdx.z;
    uint32_t pos0 = (b < batch_size) ? __ldg(pos_keep_dev + b) : 0u;
    uint32_t keep = (b < batch_size) ? __ldg(pos_keep_dev + 8u + b) : 0u;
    dspark_head_norm_rope_ctx_store_fp8_batch_impl(kc_ptrs, ks_ptrs, vc_ptrs, vs_ptrs, k, v, knorm, nkv, pos0, keep, m_width, batch_size, ring, log2_theta, eps, layout_ptr);
}


// ---------------------------------------------------------------------------
// W10.3: GPU DFlash2 pairwise Markov codebook chain selector (1 warp / lane).
// Grid: (bs, 1, 1), Block: 32. Zero SMEM, STACK:0, LOCAL:0!
// Fast vectorized path for rank == 256, top_k <= 32 (BF16 codebooks in VRAM).
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(32, 8) void smalltide_dflash2_select_chain_gpu(
    uint32_t* __restrict__ out_ids,
    float* __restrict__ out_confs,
    const uint32_t* __restrict__ anchors,
    const float* __restrict__ topk_val,
    const uint32_t* __restrict__ topk_idx,
    const float* __restrict__ h_proj,
    const uint16_t* __restrict__ pred_cb,
    const uint16_t* __restrict__ succ_cb,
    uint32_t bs,
    uint32_t n_draft,
    uint32_t rank,
    uint32_t top_k
) {
    uint32_t bi = blockIdx.x;
    if (bi >= bs) return;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t pred = anchors[bi];


    auto bf16_to_f32_dev = [](uint16_t b) -> float {
        return __uint_as_float(static_cast<uint32_t>(b) << 16);
    };

    if (rank == 256u && top_k <= 32u) {
        for (uint32_t pos = 0u; pos < n_draft; ++pos) {
            uint32_t row = bi * n_draft + pos;
            const uint4* pr4 = reinterpret_cast<const uint4*>(pred_cb + static_cast<size_t>(pred) * 256u);
            const float4* hp4 = reinterpret_cast<const float4*>(h_proj + static_cast<size_t>(row) * 256u);
            uint4 pk = __ldg(pr4 + lane);
            float4 h0 = __ldg(hp4 + lane * 2u + 0u);
            float4 h1 = __ldg(hp4 + lane * 2u + 1u);
            float q0 = bf16_to_f32_dev(static_cast<uint16_t>(pk.x & 0xFFFFu)) * h0.x;
            float q1 = bf16_to_f32_dev(static_cast<uint16_t>(pk.x >> 16))      * h0.y;
            float q2 = bf16_to_f32_dev(static_cast<uint16_t>(pk.y & 0xFFFFu)) * h0.z;
            float q3 = bf16_to_f32_dev(static_cast<uint16_t>(pk.y >> 16))      * h0.w;
            float q4 = bf16_to_f32_dev(static_cast<uint16_t>(pk.z & 0xFFFFu)) * h1.x;
            float q5 = bf16_to_f32_dev(static_cast<uint16_t>(pk.z >> 16))      * h1.y;
            float q6 = bf16_to_f32_dev(static_cast<uint16_t>(pk.w & 0xFFFFu)) * h1.z;
            float q7 = bf16_to_f32_dev(static_cast<uint16_t>(pk.w >> 16))      * h1.w;

            float my_sc = -INFINITY;
            uint32_t best_id = 0u;
            float best_sc = -INFINITY;
            size_t slot_base = static_cast<size_t>(row) * top_k;
            for (uint32_t c = 0u; c < top_k; ++c) {
                uint32_t cid = __ldg(topk_idx + slot_base + c);
                float unary = __ldg(topk_val + slot_base + c);

                const uint4* sr4 = reinterpret_cast<const uint4*>(succ_cb + static_cast<size_t>(cid) * 256u);
                uint4 sk = __ldg(sr4 + lane);
                float acc = 0.0f;
                acc = fmaf(q0, bf16_to_f32_dev(static_cast<uint16_t>(sk.x & 0xFFFFu)), acc);
                acc = fmaf(q1, bf16_to_f32_dev(static_cast<uint16_t>(sk.x >> 16)),      acc);
                acc = fmaf(q2, bf16_to_f32_dev(static_cast<uint16_t>(sk.y & 0xFFFFu)), acc);
                acc = fmaf(q3, bf16_to_f32_dev(static_cast<uint16_t>(sk.y >> 16)),      acc);
                acc = fmaf(q4, bf16_to_f32_dev(static_cast<uint16_t>(sk.z & 0xFFFFu)), acc);
                acc = fmaf(q5, bf16_to_f32_dev(static_cast<uint16_t>(sk.z >> 16)),      acc);
                acc = fmaf(q6, bf16_to_f32_dev(static_cast<uint16_t>(sk.w & 0xFFFFu)), acc);
                acc = fmaf(q7, bf16_to_f32_dev(static_cast<uint16_t>(sk.w >> 16)),      acc);
                acc = wave32_sum(acc);
                float sc_tot = unary + acc;
                if (lane == c) my_sc = sc_tot;
                if (sc_tot > best_sc) {
                    best_sc = sc_tot;
                    best_id = cid;
                }
            }
            float ev = (lane < top_k && isfinite(my_sc)) ? expf(my_sc - best_sc) : 0.0f;
            float z = wave32_sum(ev);
            if (lane == 0u) {
                out_ids[row] = best_id;
                out_confs[row] = (z > 0.0f) ? (1.0f / z) : 0.0f;
            }
            pred = best_id;
        }
        return;
    }

    // Generic fallback for any rank / top_k <= 32
    for (uint32_t pos = 0u; pos < n_draft; ++pos) {
        uint32_t row = bi * n_draft + pos;
        const uint16_t* pr = pred_cb + static_cast<size_t>(pred) * rank;
        const float* hp = h_proj + static_cast<size_t>(row) * rank;
        float my_sc = -INFINITY;
        uint32_t best_id = 0u;
        float best_sc = -INFINITY;
        size_t slot_base = static_cast<size_t>(row) * top_k;
        for (uint32_t c = 0u; c < top_k; ++c) {
            uint32_t cid = __ldg(topk_idx + slot_base + c);
            float unary = __ldg(topk_val + slot_base + c);
            const uint16_t* sr = succ_cb + static_cast<size_t>(cid) * rank;
            float acc = 0.0f;
            for (uint32_t r = lane; r < rank; r += 32u) {
                float q = bf16_to_f32_dev(__ldg(pr + r)) * __ldg(hp + r);
                acc = fmaf(q, bf16_to_f32_dev(__ldg(sr + r)), acc);
            }
            acc = wave32_sum(acc);
            float sc_tot = unary + acc;
            if (lane == c) my_sc = sc_tot;
            if (sc_tot > best_sc) {
                best_sc = sc_tot;
                best_id = cid;
            }
        }
        float ev = (lane < top_k && isfinite(my_sc)) ? expf(my_sc - best_sc) : 0.0f;
        float z = wave32_sum(ev);
        if (lane == 0u) {
            out_ids[row] = best_id;
            out_confs[row] = (z > 0.0f) ? (1.0f / z) : 0.0f;
        }
        pred = best_id;
    }
}

// Wave 7: 16-warp parallel GPU Sampled DFlash2 pairwise Markov codebook chain selector.
// Launches with Block=512 (16 warps = 1 warp per candidate!) when top_k==16 && rank==256
// (2.33x faster: 16 parallel DRAM codebook fetches instead of 16 serial fetches!), or Block=32 fallback.
// 100% bit-exact Leviathan Theorem 1 rejection sampling + xorshift64 RNG!
extern "C" __global__ __launch_bounds__(512, 2) void smalltide_dflash2_select_chain_sampled_gpu(
    uint32_t* __restrict__ out_ids,
    float* __restrict__ out_confs,
    uint32_t* __restrict__ out_q_ids,
    float* __restrict__ out_q_probs,
    const uint32_t* __restrict__ cfg_dev,
    const float* __restrict__ topk_val,
    const uint32_t* __restrict__ topk_idx,
    const float* __restrict__ h_proj,
    const uint16_t* __restrict__ pred_cb,
    const uint16_t* __restrict__ succ_cb,
    uint32_t n_draft,
    uint32_t rank,
    uint32_t top_k
) {
    st_pdl_wait();
    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    auto bf16_to_f32_dev = [](uint16_t b) -> float {
        return __uint_as_float(static_cast<uint32_t>(b) << 16);
    };

    if (blockDim.x == 512u && rank == 256u && top_k == 16u) {
        __shared__ float s_sc[16];
        __shared__ uint32_t s_cid[16];
        __shared__ uint32_t s_pred;
        float eff_temp = 0.0f;
        uint64_t rng = 0ull;
        if (wid == 0u) {
            eff_temp = __uint_as_float(cfg_dev[1]);
            rng = static_cast<uint64_t>(cfg_dev[2]) | (static_cast<uint64_t>(cfg_dev[3]) << 32);
            if (lane == 0u) s_pred = cfg_dev[0];
        }
        __syncthreads();
        for (uint32_t pos = 0u; pos < n_draft; ++pos) {
            uint32_t pred = s_pred;
            size_t slot_base = static_cast<size_t>(pos) * 16u;
            uint32_t cid = __ldg(topk_idx + slot_base + wid);
            float unary = __ldg(topk_val + slot_base + wid);
            const uint4* pr4 = reinterpret_cast<const uint4*>(pred_cb + static_cast<size_t>(pred) * 256u);
            const uint4* sr4 = reinterpret_cast<const uint4*>(succ_cb + static_cast<size_t>(cid) * 256u);
            const float4* hp4 = reinterpret_cast<const float4*>(h_proj + static_cast<size_t>(pos) * 256u);
            uint4 pk = __ldg(pr4 + lane);
            uint4 sk = __ldg(sr4 + lane);
            float4 h0 = __ldg(hp4 + lane * 2u + 0u);
            float4 h1 = __ldg(hp4 + lane * 2u + 1u);
            float acc = 0.0f;
            acc = fmaf(bf16_to_f32_dev(static_cast<uint16_t>(pk.x & 0xFFFFu)) * h0.x, bf16_to_f32_dev(static_cast<uint16_t>(sk.x & 0xFFFFu)), acc);
            acc = fmaf(bf16_to_f32_dev(static_cast<uint16_t>(pk.x >> 16))      * h0.y, bf16_to_f32_dev(static_cast<uint16_t>(sk.x >> 16)),      acc);
            acc = fmaf(bf16_to_f32_dev(static_cast<uint16_t>(pk.y & 0xFFFFu)) * h0.z, bf16_to_f32_dev(static_cast<uint16_t>(sk.y & 0xFFFFu)), acc);
            acc = fmaf(bf16_to_f32_dev(static_cast<uint16_t>(pk.y >> 16))      * h0.w, bf16_to_f32_dev(static_cast<uint16_t>(sk.y >> 16)),      acc);
            acc = fmaf(bf16_to_f32_dev(static_cast<uint16_t>(pk.z & 0xFFFFu)) * h1.x, bf16_to_f32_dev(static_cast<uint16_t>(sk.z & 0xFFFFu)), acc);
            acc = fmaf(bf16_to_f32_dev(static_cast<uint16_t>(pk.z >> 16))      * h1.y, bf16_to_f32_dev(static_cast<uint16_t>(sk.z >> 16)),      acc);
            acc = fmaf(bf16_to_f32_dev(static_cast<uint16_t>(pk.w & 0xFFFFu)) * h1.z, bf16_to_f32_dev(static_cast<uint16_t>(sk.w & 0xFFFFu)), acc);
            acc = fmaf(bf16_to_f32_dev(static_cast<uint16_t>(pk.w >> 16))      * h1.w, bf16_to_f32_dev(static_cast<uint16_t>(sk.w >> 16)),      acc);
            acc = wave32_sum(acc);
            if (lane == 0u) {
                s_sc[wid] = unary + acc;
                s_cid[wid] = cid;
            }
            __syncthreads();
            if (wid == 0u) {
                float my_sc = (lane < 16u) ? s_sc[lane] : -INFINITY;
                uint32_t my_cid = (lane < 16u) ? s_cid[lane] : 0u;
                float best_sc = my_sc;
                uint32_t best_id = my_cid;
                uint32_t best_c = lane;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    float ov = __shfl_xor_sync(0xFFFFFFFFu, best_sc, off);
                    uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_id, off);
                    uint32_t oc = __shfl_xor_sync(0xFFFFFFFFu, best_c, off);
                    if (ov > best_sc || (ov == best_sc && oc < best_c)) {
                        best_sc = ov; best_id = oi; best_c = oc;
                    }
                }
                best_sc = __shfl_sync(0xFFFFFFFFu, best_sc, 0);
                best_id = __shfl_sync(0xFFFFFFFFu, best_id, 0);

                float ev1 = (lane < 16u && isfinite(my_sc)) ? expf(my_sc - best_sc) : 0.0f;
                float z1 = wave32_sum(ev1);
                float conf = (z1 > 0.0f) ? (1.0f / z1) : 0.0f;

                uint32_t chosen = best_id;
                float my_p = 0.0f;
                if (eff_temp <= 1e-4f) {
                    uint32_t bm = __ballot_sync(0xFFFFFFFFu, (lane < 16u) && (my_sc == best_sc));
                    uint32_t b_lane = (bm != 0u) ? (__ffs(bm) - 1u) : 0u;
                    my_p = (lane == b_lane) ? 1.0f : 0.0f;
                } else {
                    float inv_t = 1.0f / eff_temp;
                    float evt = (lane < 16u && isfinite(my_sc))
                        ? ((my_sc == best_sc) ? 1.0f : expf((my_sc - best_sc) * inv_t))
                        : 0.0f;
                    float zt = wave32_sum(evt);
                    my_p = evt / fmaxf(zt, 1e-12f);

                    uint64_t x = rng;
                    if (x == 0ull) x = 0x9E3779B97F4A7C15ull;
                    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
                    rng = x;
                    float u = static_cast<float>((x * 0x2545F4914F6CDD1Dull) >> 40) * (1.0f / 16777216.0f);

                    float cdf = my_p;
                    #pragma unroll
                    for (int d = 1; d < 32; d <<= 1) {
                        float add = __shfl_up_sync(0xFFFFFFFFu, cdf, d);
                        if (lane >= static_cast<uint32_t>(d)) cdf += add;
                    }
                    uint32_t mask = __ballot_sync(0xFFFFFFFFu, (lane < 16u) && (cdf >= u));
                    uint32_t pick = (mask != 0u) ? (__ffs(mask) - 1u) : 15u;
                    chosen = __shfl_sync(0xFFFFFFFFu, my_cid, pick);
                }
                if (lane == 0u) {
                    out_ids[pos] = chosen;
                    out_confs[pos] = conf;
                    s_pred = chosen;
                }
                if (lane < 16u) {
                    out_q_ids[slot_base + lane] = my_cid;
                    out_q_probs[slot_base + lane] = my_p;
                }
            }
            __syncthreads();
        }
        return;
    }

    if (wid != 0u) return;
    uint32_t pred = cfg_dev[0];
    float eff_temp = __uint_as_float(cfg_dev[1]);
    uint64_t rng = static_cast<uint64_t>(cfg_dev[2]) | (static_cast<uint64_t>(cfg_dev[3]) << 32);

    for (uint32_t pos = 0u; pos < n_draft; ++pos) {
        size_t slot_base = static_cast<size_t>(pos) * top_k;
        float my_sc = -INFINITY;
        uint32_t my_cid = 0u;
        uint32_t best_id = 0u;
        float best_sc = -INFINITY;

        if (rank == 256u && top_k <= 32u) {
            const uint4* pr4 = reinterpret_cast<const uint4*>(pred_cb + static_cast<size_t>(pred) * 256u);
            const float4* hp4 = reinterpret_cast<const float4*>(h_proj + static_cast<size_t>(pos) * 256u);
            uint4 pk = __ldg(pr4 + lane);
            float4 h0 = __ldg(hp4 + lane * 2u + 0u);
            float4 h1 = __ldg(hp4 + lane * 2u + 1u);
            float q0 = bf16_to_f32_dev(static_cast<uint16_t>(pk.x & 0xFFFFu)) * h0.x;
            float q1 = bf16_to_f32_dev(static_cast<uint16_t>(pk.x >> 16))      * h0.y;
            float q2 = bf16_to_f32_dev(static_cast<uint16_t>(pk.y & 0xFFFFu)) * h0.z;
            float q3 = bf16_to_f32_dev(static_cast<uint16_t>(pk.y >> 16))      * h0.w;
            float q4 = bf16_to_f32_dev(static_cast<uint16_t>(pk.z & 0xFFFFu)) * h1.x;
            float q5 = bf16_to_f32_dev(static_cast<uint16_t>(pk.z >> 16))      * h1.y;
            float q6 = bf16_to_f32_dev(static_cast<uint16_t>(pk.w & 0xFFFFu)) * h1.z;
            float q7 = bf16_to_f32_dev(static_cast<uint16_t>(pk.w >> 16))      * h1.w;

            for (uint32_t c = 0u; c < top_k; ++c) {
                uint32_t cid = __ldg(topk_idx + slot_base + c);
                float unary = __ldg(topk_val + slot_base + c);
                const uint4* sr4 = reinterpret_cast<const uint4*>(succ_cb + static_cast<size_t>(cid) * 256u);
                uint4 sk = __ldg(sr4 + lane);
                float acc = 0.0f;
                acc = fmaf(q0, bf16_to_f32_dev(static_cast<uint16_t>(sk.x & 0xFFFFu)), acc);
                acc = fmaf(q1, bf16_to_f32_dev(static_cast<uint16_t>(sk.x >> 16)),      acc);
                acc = fmaf(q2, bf16_to_f32_dev(static_cast<uint16_t>(sk.y & 0xFFFFu)), acc);
                acc = fmaf(q3, bf16_to_f32_dev(static_cast<uint16_t>(sk.y >> 16)),      acc);
                acc = fmaf(q4, bf16_to_f32_dev(static_cast<uint16_t>(sk.z & 0xFFFFu)), acc);
                acc = fmaf(q5, bf16_to_f32_dev(static_cast<uint16_t>(sk.z >> 16)),      acc);
                acc = fmaf(q6, bf16_to_f32_dev(static_cast<uint16_t>(sk.w & 0xFFFFu)), acc);
                acc = fmaf(q7, bf16_to_f32_dev(static_cast<uint16_t>(sk.w >> 16)),      acc);
                acc = wave32_sum(acc);
                float sc_tot = unary + acc;
                if (lane == c) { my_sc = sc_tot; my_cid = cid; }
                if (sc_tot > best_sc) { best_sc = sc_tot; best_id = cid; }
            }
        } else {
            const uint16_t* pr = pred_cb + static_cast<size_t>(pred) * rank;
            const float* hp = h_proj + static_cast<size_t>(pos) * rank;
            for (uint32_t c = 0u; c < top_k; ++c) {
                uint32_t cid = __ldg(topk_idx + slot_base + c);
                float unary = __ldg(topk_val + slot_base + c);
                const uint16_t* sr = succ_cb + static_cast<size_t>(cid) * rank;
                float acc = 0.0f;
                for (uint32_t r = lane; r < rank; r += 32u) {
                    float q = bf16_to_f32_dev(__ldg(pr + r)) * __ldg(hp + r);
                    acc = fmaf(q, bf16_to_f32_dev(__ldg(sr + r)), acc);
                }
                acc = wave32_sum(acc);
                float sc_tot = unary + acc;
                if (lane == c) { my_sc = sc_tot; my_cid = cid; }
                if (sc_tot > best_sc) { best_sc = sc_tot; best_id = cid; }
            }
        }

        // Natural T=1.0 confidence (1 / Z1)
        float ev1 = (lane < top_k && isfinite(my_sc)) ? expf(my_sc - best_sc) : 0.0f;
        float z1 = wave32_sum(ev1);
        float conf = (z1 > 0.0f) ? (1.0f / z1) : 0.0f;

        uint32_t chosen = best_id;
        float my_p = 0.0f;
        if (eff_temp <= 1e-4f) {
            uint32_t bm = __ballot_sync(0xFFFFFFFFu, (lane < top_k) && (my_sc == best_sc));
            uint32_t b_lane = (bm != 0u) ? (__ffs(bm) - 1u) : 0u;
            my_p = (lane == b_lane) ? 1.0f : 0.0f;
        } else {
            float inv_t = 1.0f / eff_temp;
            float evt = (lane < top_k && isfinite(my_sc))
                ? ((my_sc == best_sc) ? 1.0f : expf((my_sc - best_sc) * inv_t))
                : 0.0f;
            float zt = wave32_sum(evt);
            my_p = evt / fmaxf(zt, 1e-12f);

            // Deterministic xorshift64 uniform (matches Rust host next_u)
            uint64_t x = rng;
            if (x == 0ull) x = 0x9E3779B97F4A7C15ull;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            rng = x;
            float u = static_cast<float>((x * 0x2545F4914F6CDD1Dull) >> 40) * (1.0f / 16777216.0f);

            float cdf = my_p;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                float add = __shfl_up_sync(0xFFFFFFFFu, cdf, d);
                if (lane >= static_cast<uint32_t>(d)) cdf += add;
            }
            uint32_t mask = __ballot_sync(0xFFFFFFFFu, (lane < top_k) && (cdf >= u));
            uint32_t pick = (mask != 0u) ? (__ffs(mask) - 1u) : (top_k - 1u);
            chosen = __shfl_sync(0xFFFFFFFFu, my_cid, pick);
        }

        if (lane == 0u) {
            out_ids[pos] = chosen;
            out_confs[pos] = conf;
        }
        if (lane < top_k) {
            out_q_ids[slot_base + lane] = my_cid;
            out_q_probs[slot_base + lane] = my_p;
        }
        pred = chosen;
    }
}
