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

extern "C" __global__ void smalltide_dspark_head_norm_rope(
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

extern "C" __global__ void smalltide_dspark_ctx_store_fp8(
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

extern "C" __global__ void smalltide_dspark_qk_norm_rope(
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

// ---------------------------------------------------------------------------
// DFlash 2 drafter kernels (5-layer sliding-window GQA-4 + 2-tap grouped conv + exact Top-16)
// ---------------------------------------------------------------------------
extern "C" __global__ void smalltide_dflash2_attn_fp8_split(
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

extern "C" __global__ void smalltide_dflash2_conv_prepare(
    float* __restrict__ out, const float* __restrict__ x, const float* __restrict__ coeff,
    const float* __restrict__ base, uint32_t D, uint32_t group_size
) {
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
