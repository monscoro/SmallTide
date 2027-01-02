// SmallTide CUDA (sm_120) Rows-Batched Prefill, Speculative Verify,
// Blackwell Tensor Core (m16n8k16) Grouped MoE, FlashAttention, and FP8/BF16 GEMM Kernels.

#pragma once

// ---------------------------------------------------------------------------
// 1. Batched F32 GEMM, Attn-Res Mix, Head L2 Clip, Causal Short Conv, KV Store
// ---------------------------------------------------------------------------
extern "C" __global__ void smalltide_gemm_f32_rows(
    float* __restrict__ y, const float* __restrict__ x, const float* __restrict__ w,
    uint32_t m_rows, uint32_t n_rows, uint32_t k_cols
) {
    uint32_t wid = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    uint32_t n = blockIdx.x * 4u + wid;
    uint32_t b0 = blockIdx.y * 8u;
    if (n >= n_rows || b0 >= m_rows) return;
    uint32_t bm = min(8u, m_rows - b0);
    const float4* wv = reinterpret_cast<const float4*>(w + static_cast<size_t>(n) * k_cols);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint32_t i = lane; i < (k_cols >> 2); i += 32u) {
        float4 a = wv[i];
        #pragma unroll
        for (uint32_t r = 0; r < 8u; ++r) {
            if (r < bm) {
                float4 b = reinterpret_cast<const float4*>(x + static_cast<size_t>(b0 + r) * k_cols)[i];
                acc[r] = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, acc[r]))));
            }
        }
    }
    #pragma unroll
    for (uint32_t r = 0; r < 8u; ++r) {
        if (r < bm) {
            float s = wave32_sum(acc[r]);
            if (lane == 0u) y[static_cast<size_t>(b0 + r) * n_rows + n] = s;
        }
    }
}

extern "C" __global__ void smalltide_attn_res_mix_rows_f32(
    float* __restrict__ out, const float* __restrict__ blocks, const float* __restrict__ cur,
    const float* __restrict__ queries, uint32_t num_blocks, uint32_t num_queries, uint32_t hidden,
    float eps, uint32_t normalize_values, uint32_t m_rows
) {
    uint32_t q_idx = blockIdx.x, row = blockIdx.y;
    if (q_idx >= num_queries || row >= m_rows) return;
    uint32_t total = num_blocks + 1u;
    // Fast single-pass float4 register-cached path (`hidden <= 3072 && hidden % 4 == 0 && total <= 9`,
    // launched with 192..256 threads): reads each block ONCE and uses only 2 barriers total.
    if ((hidden & 3u) == 0u && hidden <= 3072u && total <= 9u && blockDim.x <= 256u) {
        const uint32_t H4 = hidden >> 2, nt = blockDim.x, t = threadIdx.x;
        const uint32_t lane = t & 31u, wid = t >> 5, nwarps = nt >> 5;
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4* q4 = reinterpret_cast<const float4*>(queries + static_cast<size_t>(q_idx) * hidden);
        const float4* cur4 = reinterpret_cast<const float4*>(cur + static_cast<size_t>(row) * hidden);
        const float4* blk4 = reinterpret_cast<const float4*>(blocks);
        float4 qv[3];
        #pragma unroll
        for (uint32_t e = 0u; e < 3u; ++e) {
            uint32_t h4 = t + e * nt;
            qv[e] = (h4 < H4) ? __ldg(q4 + h4) : z4;
        }
        __shared__ float s_red[18][8];
        __shared__ float s_w[9];
        float4 xb[9][3];
        #pragma unroll
        for (uint32_t s = 0u; s < 9u; ++s) {
            if (s >= total) break;
            const float4* st4 = (s < num_blocks)
                ? (blk4 + (static_cast<size_t>(s) * m_rows + row) * H4)
                : cur4;
            float sq = 0.0f, dot = 0.0f;
            #pragma unroll
            for (uint32_t e = 0u; e < 3u; ++e) {
                uint32_t h4 = t + e * nt;
                float4 v = (h4 < H4) ? __ldg(st4 + h4) : z4;
                xb[s][e] = v;
                sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
                dot = fmaf(v.x, qv[e].x, fmaf(v.y, qv[e].y, fmaf(v.z, qv[e].z, fmaf(v.w, qv[e].w, dot))));
            }
            sq = wave32_sum(sq);
            dot = wave32_sum(dot);
            if (lane == 0u) {
                s_red[2u * s][wid] = sq;
                s_red[2u * s + 1u][wid] = dot;
            }
        }
        __syncthreads();
        if (t == 0u) {
            float inv_sqrt_h = rsqrtf(static_cast<float>(hidden));
            float inv_h = 1.0f / static_cast<float>(hidden);
            float sc[9], irs[9];
            float mx = -1e30f;
            for (uint32_t s = 0u; s < total; ++s) {
                float tq = 0.0f, td = 0.0f;
                for (uint32_t w = 0u; w < nwarps; ++w) {
                    tq += s_red[2u * s][w];
                    td += s_red[2u * s + 1u][w];
                }
                float ir = rsqrtf(tq * inv_h + eps);
                irs[s] = ir;
                sc[s] = td * ir * inv_sqrt_h;
                mx = fmaxf(mx, sc[s]);
            }
            float sum = 0.0f;
            for (uint32_t s = 0u; s < total; ++s) {
                sc[s] = expf(sc[s] - mx);
                sum += sc[s];
            }
            float inv_sum = 1.0f / fmaxf(sum, 1e-12f);
            for (uint32_t s = 0u; s < total; ++s) {
                s_w[s] = sc[s] * inv_sum * (normalize_values != 0u ? irs[s] : 1.0f);
            }
        }
        __syncthreads();
        float4* out4 = reinterpret_cast<float4*>(out + (static_cast<size_t>(q_idx) * m_rows + row) * hidden);
        #pragma unroll
        for (uint32_t e = 0u; e < 3u; ++e) {
            uint32_t h4 = t + e * nt;
            if (h4 < H4) {
                float4 acc = z4;
                #pragma unroll
                for (uint32_t s = 0u; s < 9u; ++s) {
                    if (s >= total) break;
                    float ws = s_w[s];
                    float4 v = xb[s][e];
                    acc.x = fmaf(ws, v.x, acc.x);
                    acc.y = fmaf(ws, v.y, acc.y);
                    acc.z = fmaf(ws, v.z, acc.z);
                    acc.w = fmaf(ws, v.w, acc.w);
                }
                out4[h4] = acc;
            }
        }
        return;
    }
    const float* query = queries + static_cast<size_t>(q_idx) * hidden;
    float* out_row = out + (static_cast<size_t>(q_idx) * m_rows + row) * hidden;
    const float* cur_row = cur + static_cast<size_t>(row) * hidden;
    __shared__ float s_scores[16];
    __shared__ float s_inv[16];
    __shared__ float s_wsq[32];
    __shared__ float s_wdot[32];
    uint32_t lane = threadIdx.x & 31u, wid = threadIdx.x >> 5;
    float inv_sqrt_h = rsqrtf(static_cast<float>(hidden));
    for (uint32_t s = 0u; s < total; ++s) {
        const float* st = (s < num_blocks) ? (blocks + (static_cast<size_t>(s) * m_rows + row) * hidden) : cur_row;
        float sq = 0.0f, dot = 0.0f;
        for (uint32_t d = threadIdx.x; d < hidden; d += blockDim.x) {
            float v = st[d];
            sq = fmaf(v, v, sq);
            dot = fmaf(v, query[d], dot);
        }
        float a = wave32_sum(sq), b = wave32_sum(dot);
        if (lane == 0u) { s_wsq[wid] = a; s_wdot[wid] = b; }
        __syncthreads();
        if (threadIdx.x == 0u) {
            float tq = 0.0f, td = 0.0f;
            for (uint32_t w = 0u; w < (blockDim.x >> 5); ++w) { tq += s_wsq[w]; td += s_wdot[w]; }
            float ir = rsqrtf(tq / static_cast<float>(hidden) + eps);
            s_inv[s] = ir;
            s_scores[s] = td * ir * inv_sqrt_h;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) {
        float m = s_scores[0];
        for (uint32_t s = 1u; s < total; ++s) m = fmaxf(m, s_scores[s]);
        float sum = 0.0f;
        for (uint32_t s = 0u; s < total; ++s) { s_scores[s] = expf(s_scores[s] - m); sum += s_scores[s]; }
        float inv = 1.0f / fmaxf(sum, 1e-12f);
        for (uint32_t s = 0u; s < total; ++s) s_scores[s] *= inv;
    }
    __syncthreads();
    for (uint32_t d = threadIdx.x; d < hidden; d += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t s = 0u; s < total; ++s) {
            const float* st = (s < num_blocks) ? (blocks + (static_cast<size_t>(s) * m_rows + row) * hidden) : cur_row;
            float v = st[d];
            if (normalize_values != 0u) v *= s_inv[s];
            acc = fmaf(s_scores[s], v, acc);
        }
        out_row[d] = acc;
    }
}

extern "C" __global__ void smalltide_head_l2_clip_rows_f32(
    float* __restrict__ x, const float* __restrict__ scale, uint32_t total_heads, uint32_t head_dim,
    uint32_t heads_per_row, float threshold, uint32_t pos0, float tau_alpha, float tau_floor
) {
    uint32_t h = blockIdx.x;
    if (h >= total_heads) return;
    float* rowp = x + static_cast<size_t>(h) * head_dim;
    const float* srow = (scale != nullptr) ? (scale + static_cast<size_t>(h % heads_per_row) * head_dim) : nullptr;
    float sq = 0.0f;
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float v = rowp[d];
        if (srow != nullptr) { v *= srow[d]; rowp[d] = v; }
        sq = fmaf(v, v, sq);
    }
    __shared__ float wsum[4];
    __shared__ float factor;
    float s = wave32_sum(sq);
    if ((threadIdx.x & 31u) == 0u) wsum[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0u) {
        float tot = 0.0f;
        for (uint32_t w = 0u; w < (blockDim.x >> 5); ++w) tot += wsum[w];
        float clip = threshold / (sqrtf(tot) + 1e-6f);
        float f = (clip < 1.0f) ? clip : 1.0f;
        if (tau_alpha != 0.0f) {
            float p = static_cast<float>(pos0 + h / heads_per_row) + 1.0f;
            f *= 1.0f + tau_alpha * logf(fmaxf(p / tau_floor, 1.0f));
        }
        factor = f;
    }
    __syncthreads();
    float f = factor;
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) rowp[d] *= f;
}

#define ST_SCONV_ROWS 16u
extern "C" __global__ void smalltide_sconv_k4_rows_f32(
    float* __restrict__ out, float* __restrict__ state, const float* __restrict__ x,
    const float* __restrict__ weight, const float* __restrict__ dyn, uint32_t dim, uint32_t head_dim,
    uint32_t m_rows, uint32_t dyn_stride, float* __restrict__ hist
) {
    // Vectorized float4-across-channels fast path when dim and head_dim are multiples of 4.
    if ((dim & 3u) == 0u && (head_dim & 3u) == 0u) {
        uint32_t c4 = blockIdx.x * blockDim.x + threadIdx.x;
        uint32_t c = c4 << 2;
        uint32_t t0 = blockIdx.y * ST_SCONV_ROWS;
        if (c >= dim || t0 >= m_rows) return;
        uint32_t t1 = min(m_rows, t0 + ST_SCONV_ROWS);
        const uint32_t dim4 = dim >> 2;
        const float4* st4 = reinterpret_cast<const float4*>(state);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        float4* out4 = reinterpret_cast<float4*>(out);
        float4* hist4 = reinterpret_cast<float4*>(hist);
        float4 s0, s1, s2;
        if (t0 == 0u) {
            s0 = st4[c4]; s1 = st4[dim4 + c4]; s2 = st4[2u * dim4 + c4];
        } else {
            s0 = x4[static_cast<size_t>(t0 - 3u) * dim4 + c4];
            s1 = x4[static_cast<size_t>(t0 - 2u) * dim4 + c4];
            s2 = x4[static_cast<size_t>(t0 - 1u) * dim4 + c4];
        }
        const float4 o1 = s1, o2 = s2;
        if (hist4 != nullptr) {
            if (t0 == 0u) { hist4[c4] = s0; hist4[dim4 + c4] = s1; hist4[2u * dim4 + c4] = s2; }
            for (uint32_t t = t0; t < t1; ++t) hist4[static_cast<size_t>(3u + t) * dim4 + c4] = x4[static_cast<size_t>(t) * dim4 + c4];
        }
        const float4* wp = reinterpret_cast<const float4*>(weight) + c;
        const float4 w0 = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3];
        const uint32_t h = (head_dim > 0u) ? (c / head_dim) : 0u;
        for (uint32_t t = t0; t < t1; ++t) {
            float4 cur = x4[static_cast<size_t>(t) * dim4 + c4];
            float y0 = fmaf(s0.x, w0.x, fmaf(s1.x, w0.y, fmaf(s2.x, w0.z, cur.x * w0.w)));
            float y1 = fmaf(s0.y, w1.x, fmaf(s1.y, w1.y, fmaf(s2.y, w1.z, cur.y * w1.w)));
            float y2 = fmaf(s0.z, w2.x, fmaf(s1.z, w2.y, fmaf(s2.z, w2.z, cur.z * w2.w)));
            float y3 = fmaf(s0.w, w3.x, fmaf(s1.w, w3.y, fmaf(s2.w, w3.z, cur.w * w3.w)));
            if (dyn != nullptr) {
                const float4 d = reinterpret_cast<const float4*>(dyn + static_cast<size_t>(t) * dyn_stride)[h];
                y0 = (cur.x + fmaf(cur.x, d.x, fmaf(s2.x, d.y, fmaf(s1.x, d.z, fmaf(s0.x, d.w, y0))))) * (1.0f / 3.0f);
                y1 = (cur.y + fmaf(cur.y, d.x, fmaf(s2.y, d.y, fmaf(s1.y, d.z, fmaf(s0.y, d.w, y1))))) * (1.0f / 3.0f);
                y2 = (cur.z + fmaf(cur.z, d.x, fmaf(s2.z, d.y, fmaf(s1.z, d.z, fmaf(s0.z, d.w, y2))))) * (1.0f / 3.0f);
                y3 = (cur.w + fmaf(cur.w, d.x, fmaf(s2.w, d.y, fmaf(s1.w, d.z, fmaf(s0.w, d.w, y3))))) * (1.0f / 3.0f);
            } else {
                const float k = 0.4472135954999579f;
                y0 = (cur.x + y0) * k; y1 = (cur.y + y1) * k; y2 = (cur.z + y2) * k; y3 = (cur.w + y3) * k;
            }
            out4[static_cast<size_t>(t) * dim4 + c4] = make_float4(y0, y1, y2, y3);
            s0 = s1; s1 = s2; s2 = cur;
        }
        if (t0 == 0u) {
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
            float4* st4_mut = reinterpret_cast<float4*>(state);
            st4_mut[c4] = n0; st4_mut[dim4 + c4] = n1; st4_mut[2u * dim4 + c4] = n2;
        }
        return;
    }
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t t0 = blockIdx.y * ST_SCONV_ROWS;
    if (c >= dim || t0 >= m_rows) return;
    uint32_t t1 = min(m_rows, t0 + ST_SCONV_ROWS);
    float s0, s1, s2;
    if (t0 == 0u) {
        s0 = state[c]; s1 = state[dim + c]; s2 = state[2u * dim + c];
    } else {
        s0 = x[static_cast<size_t>(t0 - 3u) * dim + c];
        s1 = x[static_cast<size_t>(t0 - 2u) * dim + c];
        s2 = x[static_cast<size_t>(t0 - 1u) * dim + c];
    }
    const float o1 = s1, o2 = s2;
    if (hist != nullptr) {
        if (t0 == 0u) { hist[c] = s0; hist[dim + c] = s1; hist[2u * dim + c] = s2; }
        for (uint32_t t = t0; t < t1; ++t) hist[static_cast<size_t>(3u + t) * dim + c] = x[static_cast<size_t>(t) * dim + c];
    }
    const float4 w = reinterpret_cast<const float4*>(weight)[c];
    uint32_t h = (head_dim > 0u) ? (c / head_dim) : 0u;
    for (uint32_t t = t0; t < t1; ++t) {
        float cur = x[static_cast<size_t>(t) * dim + c];
        float y = fmaf(s0, w.x, fmaf(s1, w.y, fmaf(s2, w.z, cur * w.w)));
        if (dyn != nullptr) {
            const float4 d = reinterpret_cast<const float4*>(dyn + static_cast<size_t>(t) * dyn_stride)[h];
            y = fmaf(cur, d.x, fmaf(s2, d.y, fmaf(s1, d.z, fmaf(s0, d.w, y))));
            y = (cur + y) * (1.0f / 3.0f);
        } else {
            y = (cur + y) * 0.4472135954999579f;
        }
        out[static_cast<size_t>(t) * dim + c] = y;
        s0 = s1; s1 = s2; s2 = cur;
    }
    if (t0 == 0u) {
        float n0, n1, n2;
        if (m_rows >= 3u) {
            n0 = x[static_cast<size_t>(m_rows - 3u) * dim + c];
            n1 = x[static_cast<size_t>(m_rows - 2u) * dim + c];
            n2 = x[static_cast<size_t>(m_rows - 1u) * dim + c];
        } else if (m_rows == 2u) {
            n0 = o2; n1 = x[c]; n2 = x[dim + c];
        } else {
            n0 = o1; n1 = o2; n2 = x[c];
        }
        state[c] = n0; state[dim + c] = n1; state[2u * dim + c] = n2;
    }
}

extern "C" __global__ void smalltide_kv_store_fp8_rows(
    uint8_t* __restrict__ k_cache, float* __restrict__ k_scales, uint8_t* __restrict__ v_cache,
    float* __restrict__ v_scales, const float* __restrict__ k_in, const float* __restrict__ v_in,
    uint32_t n_kv_heads, uint32_t max_seq, uint32_t head_dim, uint32_t pos0, uint32_t is_local,
    const uint32_t* __restrict__ page_table, uint32_t v_q4
) {
    uint32_t h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    if (h >= n_kv_heads || d >= head_dim) return;
    size_t src = (static_cast<size_t>(t) * n_kv_heads + h) * head_dim + d;
    float kv = k_in[src], vv = v_in[src];
    __shared__ float sk[4], sv[4];
    float km = wave32_max(fabsf(kv)), vm = wave32_max(fabsf(vv));
    if ((d & 31u) == 0u) { sk[d >> 5] = km; sv[d >> 5] = vm; }
    __syncthreads();
    float kmax = fmaxf(fmaxf(sk[0], sk[1]), fmaxf(sk[2], sk[3]));
    float ks = (kmax > 0.0f) ? (kmax / 448.0f) : 1.0f;
    uint32_t pos = pos0 + t;
    uint32_t slot = (is_local != 0u) ? (pos % max_seq) : pos;
    size_t si = static_cast<size_t>(kv_phys(page_table, slot)) * n_kv_heads + h;
    if (d == 0u) k_scales[si] = ks;
    k_cache[si * head_dim + d] = encode_fp8_e4m3fn(kv / ks);
    if (v_q4 != 0u) {
        kv_store_v_q4(v_cache, v_scales, si, d, vv);
    } else {
        float vmax = fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[2], sv[3]));
        float vs = (vmax > 0.0f) ? (vmax / 448.0f) : 1.0f;
        if (d == 0u) v_scales[si] = vs;
        v_cache[si * head_dim + d] = encode_fp8_e4m3fn(vv / vs);
    }
}

extern "C" __global__ void smalltide_attn_prefill_fp8(
    float* __restrict__ out, const float* __restrict__ q, const uint8_t* __restrict__ k_cache,
    const float* __restrict__ k_scales, const uint8_t* __restrict__ v_cache, const float* __restrict__ v_scales,
    const float* __restrict__ rel_table, const float* __restrict__ sinks, uint32_t n_q_heads, uint32_t n_kv_heads,
    uint32_t max_seq, uint32_t window, uint32_t pos0, uint32_t rel_extent, float inv_sqrt_d,
    const uint32_t* __restrict__ page_table, uint32_t v_q4
) {
    uint32_t kvh = blockIdx.x, t = blockIdx.y;
    if (kvh >= n_kv_heads) return;
    uint32_t g = n_q_heads / n_kv_heads;
    uint32_t qh0 = kvh * g;
    uint32_t p = pos0 + t;
    uint32_t k_start = (window != 0u && p + 1u > window) ? (p + 1u - window) : 0u;
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const float* qrow = q + static_cast<size_t>(t) * n_q_heads * 128u;
    float4 qv[3];
    for (uint32_t i = 0u; i < 3u; ++i) {
        qv[i] = (i < g) ? reinterpret_cast<const float4*>(qrow + (qh0 + i) * 128u)[lane] : make_float4(0, 0, 0, 0);
    }
    const float* rel[3];
    for (uint32_t i = 0u; i < 3u; ++i) {
        rel[i] = (rel_table != nullptr && i < g)
            ? rel_table + (static_cast<size_t>(t) * n_q_heads + qh0 + i) * rel_extent : nullptr;
    }
    const float LOG2E = 1.4426950408889634f;
    float sc_mul = inv_sqrt_d * LOG2E;
    float m[3] = {-1e30f, -1e30f, -1e30f}, l[3] = {0, 0, 0};
    float4 o[3] = {make_float4(0, 0, 0, 0), make_float4(0, 0, 0, 0), make_float4(0, 0, 0, 0)};
    const uint8_t* kb = k_cache + static_cast<size_t>(kvh) * 128u;
    const uint8_t* vb = v_cache + static_cast<size_t>(kvh) * 128u;
    (void)vb;
    const float* ksb = k_scales + kvh;
    const float* vsb = v_scales + kvh;
    const size_t kv_stride = static_cast<size_t>(n_kv_heads) * 128u;
    for (uint32_t kp = k_start + warp; kp <= p; kp += 4u) {
        uint32_t slot = kv_phys(page_table, (window != 0u) ? (kp % max_seq) : kp);
        uint32_t dist = p - kp;
        float4 kf = decode_fp8x4(reinterpret_cast<const uint32_t*>(kb + static_cast<size_t>(slot) * kv_stride)[lane]);
        float kscale = ksb[static_cast<size_t>(slot) * n_kv_heads] * sc_mul;
        float vx, vy, vz, vw;
        if (v_q4 != 0u) {
            float4 vv = kv_load_v_q4(v_cache, v_scales, static_cast<size_t>(slot) * n_kv_heads + kvh, lane);
            vx = vv.x; vy = vv.y; vz = vv.z; vw = vv.w;
        } else {
            float4 vf = decode_fp8x4(reinterpret_cast<const uint32_t*>(vb + static_cast<size_t>(slot) * kv_stride)[lane]);
            float vscale = vsb[static_cast<size_t>(slot) * n_kv_heads];
            vx = vf.x * vscale; vy = vf.y * vscale; vz = vf.z * vscale; vw = vf.w * vscale;
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 3u; ++i) {
            if (i >= g) break;
            float d = fmaf(kf.x, qv[i].x, fmaf(kf.y, qv[i].y, fmaf(kf.z, qv[i].z, kf.w * qv[i].w)));
            float rb = (rel[i] != nullptr && dist < rel_extent) ? rel[i][dist] * LOG2E : 0.0f;
            float sc = wave32_sum(d) * kscale + rb;
            float mn = fmaxf(m[i], sc);
            float al = exp2f(m[i] - mn), pr = exp2f(sc - mn);
            l[i] = l[i] * al + pr; m[i] = mn;
            o[i].x = fmaf(vx, pr, o[i].x * al); o[i].y = fmaf(vy, pr, o[i].y * al);
            o[i].z = fmaf(vz, pr, o[i].z * al); o[i].w = fmaf(vw, pr, o[i].w * al);
        }
    }
    __shared__ float s_m[4], s_l[4];
    __shared__ float4 s_o[4][32];
    for (uint32_t i = 0u; i < g && i < 3u; ++i) {
        if (lane == 0u) { s_m[warp] = m[i]; s_l[warp] = l[i]; }
        s_o[warp][lane] = o[i];
        __syncthreads();
        if (warp == 0u) {
            uint32_t qh = qh0 + i;
            float sink = (sinks != nullptr) ? sinks[static_cast<size_t>(t) * n_q_heads + qh] * LOG2E : -1e30f;
            float mb = sink;
            for (uint32_t w = 0u; w < 4u; ++w) if (s_l[w] > 0.0f) mb = fmaxf(mb, s_m[w]);
            float lb = (sinks != nullptr) ? exp2f(sink - mb) : 0.0f;
            float4 ob = make_float4(0, 0, 0, 0);
            for (uint32_t w = 0u; w < 4u; ++w) {
                if (s_l[w] > 0.0f) {
                    float f = exp2f(s_m[w] - mb);
                    lb += s_l[w] * f;
                    float4 ow = s_o[w][lane];
                    ob.x = fmaf(ow.x, f, ob.x); ob.y = fmaf(ow.y, f, ob.y);
                    ob.z = fmaf(ow.z, f, ob.z); ob.w = fmaf(ow.w, f, ob.w);
                }
            }
            float inv = (lb > 1e-30f) ? 1.0f / lb : 0.0f;
            ob.x *= inv; ob.y *= inv; ob.z *= inv; ob.w *= inv;
            reinterpret_cast<float4*>(out + (static_cast<size_t>(t) * n_q_heads + qh) * 128u)[lane] = ob;
        }
        __syncthreads();
    }
}

extern "C" __global__ void smalltide_router_topk8_rows(
    uint32_t* __restrict__ route, const float* __restrict__ logits, const float* __restrict__ bias,
    float route_scale, uint32_t row_stride_words
) {
    uint32_t row = blockIdx.x, e = threadIdx.x;
    __shared__ float s_sel[128];
    __shared__ float s_score[128];
    __shared__ float s_bv[4];
    __shared__ uint32_t s_bi[4];
    __shared__ uint32_t s_ids[8];
    float lg = logits[static_cast<size_t>(row) * 128u + e];
    float sc = 1.0f / (1.0f + expf(-lg));
    s_score[e] = sc;
    s_sel[e] = sc + ((bias != nullptr) ? bias[e] : 0.0f);
    __syncthreads();
    // Rank of this expert among the 128 (higher score first, lower index on a tie): the 8 picks of
    // eight argmax rounds are the experts of rank 0..7, in that order, without the 16 barriers.
    {
        (void)s_bv; (void)s_bi;
        float mine = s_sel[e];
        uint32_t rank = 0u;
        for (uint32_t j = 0u; j < 128u; ++j) {
            float o = s_sel[j];
            rank += (o > mine || (o == mine && j < e)) ? 1u : 0u;
        }
        if (rank < 8u) s_ids[rank] = e;
    }
    __syncthreads();
    if (e == 0u) {
        float sum = 0.0f;
        for (uint32_t k = 0u; k < 8u; ++k) sum += s_score[s_ids[k]];
        float f = route_scale / (sum + 1e-20f);
        uint32_t* r = route + static_cast<size_t>(row) * row_stride_words;
        for (uint32_t k = 0u; k < 8u; ++k) {
            r[k] = s_ids[k];
            r[8u + k] = __float_as_uint(s_score[s_ids[k]] * f);
        }
    }
}

extern "C" __global__ void smalltide_loop_control_prep_rows_f32(
    float* __restrict__ out, const float* __restrict__ cur, const float* __restrict__ msg,
    uint32_t hidden, float eps
) {
    uint32_t row = blockIdx.y;
    const float* src = ((blockIdx.x == 0u) ? cur : msg) + static_cast<size_t>(row) * hidden;
    float* dst = out + (static_cast<size_t>(row) * 2u + blockIdx.x) * hidden;
    float sq = 0.0f;
    for (uint32_t d = threadIdx.x; d < hidden; d += blockDim.x) { float v = src[d]; sq = fmaf(v, v, sq); }
    __shared__ float s_w[32];
    __shared__ float inv;
    float ws = wave32_sum(sq);
    if ((threadIdx.x & 31u) == 0u) s_w[threadIdx.x >> 5] = ws;
    __syncthreads();
    if (threadIdx.x == 0u) {
        float t = 0.0f;
        for (uint32_t w = 0u; w < (blockDim.x >> 5); ++w) t += s_w[w];
        inv = rsqrtf(t / static_cast<float>(hidden) + eps);
    }
    __syncthreads();
    for (uint32_t d = threadIdx.x; d < hidden; d += blockDim.x) dst[d] = src[d] * inv;
}

// ---------------------------------------------------------------------------
// 2. Scalar Expert-Grouped MoE + Reduce
// ---------------------------------------------------------------------------
#define ST_MOE_PAIRS 16u
#define ST_MOE_ROWS_PER_WARP 8u

__device__ __forceinline__ void moe_dot_nvfp4_multi(
    float* acc, const float* __restrict__ x, const uint32_t* __restrict__ prow, uint32_t np,
    const uint8_t* __restrict__ w_row, const uint8_t* __restrict__ s_row, uint32_t k_cols, uint32_t x_stride,
    uint32_t lane
) {
    const uint2* wv = reinterpret_cast<const uint2*>(w_row);
    for (uint32_t b = lane; b < (k_cols >> 4); b += 32u) {
        uint2 w8 = wv[b];
        float bs = decode_fp8_e4m3fn(s_row[b]);
        float4 ev0, od0, ev1, od1;
        e2m1x8(w8.x, ev0, od0);
        e2m1x8(w8.y, ev1, od1);
        for (uint32_t pi = 0u; pi < np; ++pi) {
            const float4* xv = reinterpret_cast<const float4*>(x + static_cast<size_t>(prow[pi]) * x_stride) + (b << 2);
            float4 a = xv[0], c = xv[1], d = xv[2], e = xv[3];
            float s = ev0.x * a.x;
            s = fmaf(od0.x, a.y, s); s = fmaf(ev0.y, a.z, s); s = fmaf(od0.y, a.w, s);
            s = fmaf(ev0.z, c.x, s); s = fmaf(od0.z, c.y, s); s = fmaf(ev0.w, c.z, s); s = fmaf(od0.w, c.w, s);
            s = fmaf(ev1.x, d.x, s); s = fmaf(od1.x, d.y, s); s = fmaf(ev1.y, d.z, s); s = fmaf(od1.y, d.w, s);
            s = fmaf(ev1.z, e.x, s); s = fmaf(od1.z, e.y, s); s = fmaf(ev1.w, e.z, s); s = fmaf(od1.w, e.w, s);
            acc[pi] = fmaf(s, bs, acc[pi]);
        }
    }
}

__device__ __forceinline__ void moe_dot_mxfp8_multi(
    uint32_t dtype_tag,
    float* acc, const float* __restrict__ x, const uint32_t* __restrict__ prow, uint32_t np,
    const uint8_t* __restrict__ w_row, const uint8_t* __restrict__ s_row, uint32_t k_cols, uint32_t x_stride,
    uint32_t lane
) {
    const uint4* wv = reinterpret_cast<const uint4*>(w_row);
    for (uint32_t b = lane; b < (k_cols >> 5); b += 32u) {
        float bs = fp8_block_scale(dtype_tag, s_row, b << 5);
        uint4 wa = wv[b * 2u], wb = wv[b * 2u + 1u];
        float4 d0 = decode_fp8x4(wa.x), d1 = decode_fp8x4(wa.y), d2 = decode_fp8x4(wa.z), d3 = decode_fp8x4(wa.w);
        float4 d4 = decode_fp8x4(wb.x), d5 = decode_fp8x4(wb.y), d6 = decode_fp8x4(wb.z), d7 = decode_fp8x4(wb.w);
        for (uint32_t pi = 0u; pi < np; ++pi) {
            const float4* xv = reinterpret_cast<const float4*>(x + static_cast<size_t>(prow[pi]) * x_stride) + (b << 3);
            float4 x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3], x4 = xv[4], x5 = xv[5], x6 = xv[6], x7 = xv[7];
            float s = 0.0f;
            s = fmaf(d0.x, x0.x, s); s = fmaf(d0.y, x0.y, s); s = fmaf(d0.z, x0.z, s); s = fmaf(d0.w, x0.w, s);
            s = fmaf(d1.x, x1.x, s); s = fmaf(d1.y, x1.y, s); s = fmaf(d1.z, x1.z, s); s = fmaf(d1.w, x1.w, s);
            s = fmaf(d2.x, x2.x, s); s = fmaf(d2.y, x2.y, s); s = fmaf(d2.z, x2.z, s); s = fmaf(d2.w, x2.w, s);
            s = fmaf(d3.x, x3.x, s); s = fmaf(d3.y, x3.y, s); s = fmaf(d3.z, x3.z, s); s = fmaf(d3.w, x3.w, s);
            s = fmaf(d4.x, x4.x, s); s = fmaf(d4.y, x4.y, s); s = fmaf(d4.z, x4.z, s); s = fmaf(d4.w, x4.w, s);
            s = fmaf(d5.x, x5.x, s); s = fmaf(d5.y, x5.y, s); s = fmaf(d5.z, x5.z, s); s = fmaf(d5.w, x5.w, s);
            s = fmaf(d6.x, x6.x, s); s = fmaf(d6.y, x6.y, s); s = fmaf(d6.z, x6.z, s); s = fmaf(d6.w, x6.w, s);
            s = fmaf(d7.x, x7.x, s); s = fmaf(d7.y, x7.y, s); s = fmaf(d7.z, x7.z, s); s = fmaf(d7.w, x7.w, s);
            acc[pi] = fmaf(s, bs, acc[pi]);
        }
    }
}

extern "C" __global__ void smalltide_moe_w13_grouped(
    float* __restrict__ mid, const float* __restrict__ x, const uint8_t* __restrict__ pool,
    const uint32_t* __restrict__ work, const uint32_t* __restrict__ pairs, uint64_t slab_stride,
    uint32_t hidden, uint32_t inter, float gate_cap, float up_cap
) {
    uint32_t wi = blockIdx.x;
    uint32_t slot = work[wi * 4u], p0 = work[wi * 4u + 1u], np = work[wi * 4u + 2u];
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    __shared__ uint32_t s_rows[ST_MOE_PAIRS];
    __shared__ uint32_t s_pairs[ST_MOE_PAIRS];
    if (threadIdx.x < np) { uint32_t pr = pairs[p0 + threadIdx.x]; s_pairs[threadIdx.x] = pr; s_rows[threadIdx.x] = pr >> 3; }
    __syncthreads();
    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint8_t* w13 = slab + hdr->w13_weight_offset;
    const uint8_t* s13 = slab + hdr->w13_scale_offset;
    uint32_t r0 = (blockIdx.y * (blockDim.x >> 5) + warp) * ST_MOE_ROWS_PER_WARP;
    for (uint32_t rr = 0u; rr < ST_MOE_ROWS_PER_WARP; ++rr) {
        uint32_t r = r0 + rr;
        if (r >= inter) break;
        float ga[ST_MOE_PAIRS], ua[ST_MOE_PAIRS];
        for (uint32_t i = 0u; i < ST_MOE_PAIRS; ++i) { ga[i] = 0.0f; ua[i] = 0.0f; }
        if (hdr->dtype_tag == 0u) {
            size_t ws = hidden >> 1, ss = hidden >> 4;
            moe_dot_nvfp4_multi(ga, x, s_rows, np, w13 + (2u * r) * ws, s13 + (2u * r) * ss, hidden, hidden, lane);
            moe_dot_nvfp4_multi(ua, x, s_rows, np, w13 + (2u * r + 1u) * ws, s13 + (2u * r + 1u) * ss, hidden, hidden, lane);
        } else {
            size_t ws = hidden, ss = hidden >> 5;
            moe_dot_mxfp8_multi(hdr->dtype_tag, ga, x, s_rows, np, w13 + (2u * r) * ws, s13 + (2u * r) * ss, hidden, hidden, lane);
            moe_dot_mxfp8_multi(hdr->dtype_tag, ua, x, s_rows, np, w13 + (2u * r + 1u) * ws, s13 + (2u * r + 1u) * ss, hidden, hidden, lane);
        }
        float osc = (hdr->dtype_tag == 0u) ? hdr->w13_outer_scale : 1.0f;
        float osc_u = (hdr->dtype_tag == 0u) ? slab_w3_outer(hdr) : 1.0f;
        float gc = slab_plain_swiglu(hdr) ? 0.0f : gate_cap;
        float uc = slab_plain_swiglu(hdr) ? 0.0f : up_cap;
        for (uint32_t pi = 0u; pi < np; ++pi) {
            float g = wave32_sum(ga[pi]) * osc;
            float u = wave32_sum(ua[pi]) * osc_u;
            if (lane == 0u) mid[static_cast<size_t>(s_pairs[pi]) * inter + r] = situ_f32(g, u, gc, uc);
        }
    }
}

extern "C" __global__ void smalltide_moe_w2_grouped(
    float* __restrict__ tmp, const float* __restrict__ mid, const uint8_t* __restrict__ pool,
    const uint32_t* __restrict__ work, const uint32_t* __restrict__ pairs, const uint32_t* __restrict__ route,
    uint64_t slab_stride, uint32_t hidden, uint32_t inter
) {
    uint32_t wi = blockIdx.x;
    uint32_t slot = work[wi * 4u], p0 = work[wi * 4u + 1u], np = work[wi * 4u + 2u];
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    __shared__ uint32_t s_pairs[ST_MOE_PAIRS];
    __shared__ float s_w[ST_MOE_PAIRS];
    if (threadIdx.x < np) {
        uint32_t pr = pairs[p0 + threadIdx.x];
        s_pairs[threadIdx.x] = pr;
        s_w[threadIdx.x] = __uint_as_float(route[(pr >> 3) * 16u + 8u + (pr & 7u)]);
    }
    __syncthreads();
    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint8_t* w2 = slab + hdr->w2_weight_offset;
    const uint8_t* s2 = slab + hdr->w2_scale_offset;
    uint32_t h0 = (blockIdx.y * (blockDim.x >> 5) + warp) * ST_MOE_ROWS_PER_WARP;
    for (uint32_t hh = 0u; hh < ST_MOE_ROWS_PER_WARP; ++hh) {
        uint32_t h = h0 + hh;
        if (h >= hidden) break;
        float acc[ST_MOE_PAIRS];
        for (uint32_t i = 0u; i < ST_MOE_PAIRS; ++i) acc[i] = 0.0f;
        if (hdr->dtype_tag == 0u) {
            moe_dot_nvfp4_multi(acc, mid, s_pairs, np, w2 + static_cast<size_t>(h) * (inter >> 1),
                                s2 + static_cast<size_t>(h) * (inter >> 4), inter, inter, lane);
        } else {
            moe_dot_mxfp8_multi(hdr->dtype_tag, acc, mid, s_pairs, np, w2 + static_cast<size_t>(h) * inter,
                                s2 + static_cast<size_t>(h) * (inter >> 5), inter, inter, lane);
        }
        float osc = (hdr->dtype_tag == 0u) ? hdr->w2_outer_scale : 1.0f;
        for (uint32_t pi = 0u; pi < np; ++pi) {
            float v = wave32_sum(acc[pi]) * osc;
            if (lane == 0u) tmp[static_cast<size_t>(s_pairs[pi]) * hidden + h] = v * s_w[pi];
        }
    }
}

extern "C" __global__ void smalltide_moe_reduce_rows(
    float* __restrict__ out, const float* __restrict__ tmp, uint32_t hidden
) {
    uint32_t h = blockIdx.x * blockDim.x + threadIdx.x, m = blockIdx.y;
    if (h >= hidden) return;
    const float* t = tmp + static_cast<size_t>(m) * 8u * hidden + h;
    float s = 0.0f;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) s += t[static_cast<size_t>(k) * hidden];
    out[static_cast<size_t>(m) * hidden + h] = s;
}

// ---------------------------------------------------------------------------
// 3. Tensor Core (mma.sync.aligned.m16n8k16) Grouped MoE (v1, v2, m64)
//    Note: In NVIDIA m16n8k16 output layout, (v[0],v[1]), (v[2],v[3]), (v[4],v[5]), (v[6],v[7])
//    pair adjacent columns (2r, 2r+1) = (gate, up) inside the SAME thread (zero shuffle for SiTU!).
// ---------------------------------------------------------------------------
extern "C" __global__ void smalltide_f32_to_f16(__half* __restrict__ out, const float* __restrict__ in, uint32_t n) {
    uint32_t i = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
    if (i + 3u < n) {
        float4 v = reinterpret_cast<const float4*>(in)[i >> 2];
        out[i] = __float2half_rn(v.x); out[i + 1u] = __float2half_rn(v.y);
        out[i + 2u] = __float2half_rn(v.z); out[i + 3u] = __float2half_rn(v.w);
    } else {
        for (; i < n; ++i) out[i] = __float2half_rn(in[i]);
    }
}

// Helper: load 4 consecutive weight values at k = kb..kb+3 as two packed f16x2 (b0, b1).
__device__ __forceinline__ void mma_load_w4_f16x2(
    uint32_t tag, const uint8_t* __restrict__ w_row, const uint8_t* __restrict__ s_row,
    uint32_t kb, uint32_t& b0, uint32_t& b1
) {
    if (tag == 0u) {
        uint16_t w16 = *reinterpret_cast<const uint16_t*>(w_row + (kb >> 1));
        float s = decode_fp8_e4m3fn(s_row[kb >> 4]);
        e2m1x4_to_f16x2_pair(w16, s, b0, b1);
    } else {
        uint32_t w32 = *reinterpret_cast<const uint32_t*>(w_row + kb);
        float s = fp8_block_scale(tag, s_row, kb);
        float4 f = decode_fp8x4(w32);
        b0 = pack_f16x2_rn(f.x * s, f.y * s);
        b1 = pack_f16x2_rn(f.z * s, f.w * s);
    }
}

extern "C" __global__ void smalltide_moe_w13_grouped_wmma(
    float* __restrict__ mid, const float* __restrict__ x, const uint8_t* __restrict__ pool,
    const uint32_t* __restrict__ work, const uint32_t* __restrict__ pairs, uint64_t slab_stride,
    uint32_t hidden, uint32_t inter, float gate_cap, float up_cap
) {
    uint32_t wi = blockIdx.x;
    uint32_t slot = work[wi * 4u], p0 = work[wi * 4u + 1u], np = work[wi * 4u + 2u];
    if (np == 0u) return;
    uint32_t warp = threadIdx.x >> 5, l = threadIdx.x & 31u;
    uint32_t g = l >> 2, tid = l & 3u;
    __shared__ uint32_t s_pairs[ST_MOE_PAIRS];
    if (threadIdx.x < np) s_pairs[threadIdx.x] = pairs[p0 + threadIdx.x];
    __syncthreads();
    uint32_t n0 = (blockIdx.y * (blockDim.x >> 5) + warp) * 16u;
    if (n0 >= 2u * inter) return;
    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    uint32_t tag = hdr->dtype_tag;
    size_t wrow = (tag == 0u) ? (hidden >> 1) : hidden;
    size_t srow = (tag == 0u) ? (hidden >> 4) : (hidden >> 5);
    const uint8_t* w_lo = slab + hdr->w13_weight_offset + (n0 + g) * wrow;
    const uint8_t* s_lo = slab + hdr->w13_scale_offset  + (n0 + g) * srow;
    const uint8_t* w_hi = slab + hdr->w13_weight_offset + (n0 + 8u + g) * wrow;
    const uint8_t* s_hi = slab + hdr->w13_scale_offset  + (n0 + 8u + g) * srow;
    bool ok0 = g < np, ok1 = (g + 8u) < np;
    const float* xr0 = x + static_cast<size_t>(ok0 ? (s_pairs[g] >> 3) : 0u) * hidden;
    const float* xr1 = x + static_cast<size_t>(ok1 ? (s_pairs[g + 8u] >> 3) : 0u) * hidden;
    MmaTile16x16 c = mma_zero();
    for (uint32_t k = 0u; k < hidden; k += 16u) {
        uint32_t kb = k + tid * 4u;
        float4 xa = ok0 ? *reinterpret_cast<const float4*>(xr0 + kb) : make_float4(0, 0, 0, 0);
        float4 xb = ok1 ? *reinterpret_cast<const float4*>(xr1 + kb) : make_float4(0, 0, 0, 0);
        uint32_t a0 = pack_f16x2_rn(xa.x, xa.y), a2 = pack_f16x2_rn(xa.z, xa.w);
        uint32_t a1 = pack_f16x2_rn(xb.x, xb.y), a3 = pack_f16x2_rn(xb.z, xb.w);
        uint32_t b0l, b1l, b0h, b1h;
        mma_load_w4_f16x2(tag, w_lo, s_lo, kb, b0l, b1l);
        mma_load_w4_f16x2(tag, w_hi, s_hi, kb, b0h, b1h);
        st_mma_16x16x16_f16(c, a0, a1, a2, a3, b0l, b1l, b0h, b1h);
    }
    float osc = (tag == 0u) ? hdr->w13_outer_scale : 1.0f;
    float osc_u = (tag == 0u) ? slab_w3_outer(hdr) : 1.0f;
    float gc = slab_plain_swiglu(hdr) ? 0.0f : gate_cap;
    float uc = slab_plain_swiglu(hdr) ? 0.0f : up_cap;
    uint32_t r0 = (n0 >> 1) + tid;
    uint32_t r1 = (n0 >> 1) + 4u + tid;
    if (ok0) {
        size_t base = static_cast<size_t>(s_pairs[g]) * inter;
        if (r0 < inter) mid[base + r0] = situ_f32(c.v[0] * osc, c.v[1] * osc_u, gc, uc);
        if (r1 < inter) mid[base + r1] = situ_f32(c.v[4] * osc, c.v[5] * osc_u, gc, uc);
    }
    if (ok1) {
        size_t base = static_cast<size_t>(s_pairs[g + 8u]) * inter;
        if (r0 < inter) mid[base + r0] = situ_f32(c.v[2] * osc, c.v[3] * osc_u, gc, uc);
        if (r1 < inter) mid[base + r1] = situ_f32(c.v[6] * osc, c.v[7] * osc_u, gc, uc);
    }
}

extern "C" __global__ void smalltide_moe_w2_grouped_wmma(
    float* __restrict__ tmp, const float* __restrict__ mid, const uint8_t* __restrict__ pool,
    const uint32_t* __restrict__ work, const uint32_t* __restrict__ pairs, const uint32_t* __restrict__ route,
    uint64_t slab_stride, uint32_t hidden, uint32_t inter
) {
    uint32_t wi = blockIdx.x;
    uint32_t slot = work[wi * 4u], p0 = work[wi * 4u + 1u], np = work[wi * 4u + 2u];
    if (np == 0u) return;
    uint32_t warp = threadIdx.x >> 5, l = threadIdx.x & 31u;
    uint32_t g = l >> 2, tid = l & 3u;
    __shared__ uint32_t s_pairs[ST_MOE_PAIRS];
    __shared__ float s_w[ST_MOE_PAIRS];
    if (threadIdx.x < np) {
        uint32_t pr = pairs[p0 + threadIdx.x];
        s_pairs[threadIdx.x] = pr;
        s_w[threadIdx.x] = __uint_as_float(route[(pr >> 3) * 16u + 8u + (pr & 7u)]);
    }
    __syncthreads();
    uint32_t n0 = (blockIdx.y * (blockDim.x >> 5) + warp) * 16u;
    if (n0 >= hidden) return;
    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    uint32_t tag = hdr->dtype_tag;
    size_t wrow = (tag == 0u) ? (inter >> 1) : inter;
    size_t srow = (tag == 0u) ? (inter >> 4) : (inter >> 5);
    const uint8_t* w_lo = slab + hdr->w2_weight_offset + (n0 + g) * wrow;
    const uint8_t* s_lo = slab + hdr->w2_scale_offset  + (n0 + g) * srow;
    const uint8_t* w_hi = slab + hdr->w2_weight_offset + (n0 + 8u + g) * wrow;
    const uint8_t* s_hi = slab + hdr->w2_scale_offset  + (n0 + 8u + g) * srow;
    bool ok0 = g < np, ok1 = (g + 8u) < np;
    const float* ar0 = mid + static_cast<size_t>(ok0 ? s_pairs[g] : 0u) * inter;
    const float* ar1 = mid + static_cast<size_t>(ok1 ? s_pairs[g + 8u] : 0u) * inter;
    MmaTile16x16 c = mma_zero();
    for (uint32_t k = 0u; k < inter; k += 16u) {
        uint32_t kb = k + tid * 4u;
        float4 xa = ok0 ? *reinterpret_cast<const float4*>(ar0 + kb) : make_float4(0, 0, 0, 0);
        float4 xb = ok1 ? *reinterpret_cast<const float4*>(ar1 + kb) : make_float4(0, 0, 0, 0);
        uint32_t a0 = pack_f16x2_rn(xa.x, xa.y), a2 = pack_f16x2_rn(xa.z, xa.w);
        uint32_t a1 = pack_f16x2_rn(xb.x, xb.y), a3 = pack_f16x2_rn(xb.z, xb.w);
        uint32_t b0l, b1l, b0h, b1h;
        mma_load_w4_f16x2(tag, w_lo, s_lo, kb, b0l, b1l);
        mma_load_w4_f16x2(tag, w_hi, s_hi, kb, b0h, b1h);
        st_mma_16x16x16_f16(c, a0, a1, a2, a3, b0l, b1l, b0h, b1h);
    }
    float osc = (tag == 0u) ? hdr->w2_outer_scale : 1.0f;
    uint32_t c0 = n0 + tid * 2u, c1 = c0 + 1u, c2 = n0 + 8u + tid * 2u, c3 = c2 + 1u;
    if (ok0) {
        float mul = osc * s_w[g];
        float* dst = tmp + static_cast<size_t>(s_pairs[g]) * hidden;
        if (c0 < hidden) dst[c0] = c.v[0] * mul;
        if (c1 < hidden) dst[c1] = c.v[1] * mul;
        if (c2 < hidden) dst[c2] = c.v[4] * mul;
        if (c3 < hidden) dst[c3] = c.v[5] * mul;
    }
    if (ok1) {
        float mul = osc * s_w[g + 8u];
        float* dst = tmp + static_cast<size_t>(s_pairs[g + 8u]) * hidden;
        if (c0 < hidden) dst[c0] = c.v[2] * mul;
        if (c1 < hidden) dst[c1] = c.v[3] * mul;
        if (c2 < hidden) dst[c2] = c.v[6] * mul;
        if (c3 < hidden) dst[c3] = c.v[7] * mul;
    }
}

// Multi-M-tile f16-activation Blackwell Tensor Core K-dot helper (MG = 1..4 M-tiles of 16 rows).
// K % 64 == 0. Each thread `tid = 0..3` owns 16 consecutive K elements per 64-K block (`k + tid*16`):
//   - NVFP4: 1 uint2 (8 bytes) = 1 exact 16-element scale block!
//   - MXFP8: 1 uint4 (16 bytes) = half of 1 32-element UE8M0 scale block!
//   - f16 A: 2 uint4 (32 bytes) per row, zero shuffles!
template <uint32_t MG, bool SKIP_HI = false>
__device__ __forceinline__ void mma_dot_k_mg(
    uint32_t tag,
    const __half* const ar0[MG], const __half* const ar1[MG],
    const bool ok0[MG], const bool ok1[MG],
    const uint8_t* __restrict__ w_lo, const uint8_t* __restrict__ s_lo,
    const uint8_t* __restrict__ w_hi, const uint8_t* __restrict__ s_hi,
    uint32_t K, uint32_t tid,
    MmaTile16x16 c[MG]
) {
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    if (tag == 0u) {
        if ((K & 127u) == 0u) {
            uint32_t g = (threadIdx.x & 31u) >> 2;
            for (uint32_t k0 = 0u; k0 < K; k0 += 512u) {
                uint32_t rem = min(4u, (K - k0) >> 7);
                uint32_t s_base = k0 >> 4;
                uint2 scl_pack = (tid < rem) ? *reinterpret_cast<const uint2*>(s_lo + s_base + tid * 8u) : make_uint2(0u, 0u);
                uint2 sch_pack = (tid < rem) ? *reinterpret_cast<const uint2*>(s_hi + s_base + tid * 8u) : make_uint2(0u, 0u);
                // The weights of the 4 sub-blocks are loaded before the first is decoded: with one
                // load per sub-block right before its use the warp pays a memory round trip 18
                // times in a row (cold expert weights in a decode / verify pass: 13.5 -> 12.9 ms
                // per step; keeping a whole block or ping-pong in flight ahead measured slower).
                uint4 wl4[4], wh4[4];
                #pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q) {
                    uint32_t base = k0 + q * 128u + tid * 32u;
                    wl4[q] = (q < rem) ? *reinterpret_cast<const uint4*>(w_lo + (base >> 1)) : zero4;
                    wh4[q] = (q < rem) ? *reinterpret_cast<const uint4*>(w_hi + (base >> 1)) : zero4;
                }
                #pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q) {
                    if (q >= rem) break;
                    uint32_t base = k0 + q * 128u + tid * 32u;
                    uint4 wl = wl4[q];
                    uint4 wh = wh4[q];
                    uint32_t src_lane = (g << 2) | q;
                    uint32_t sl_lo = __shfl_sync(0xFFFFFFFFu, scl_pack.x, src_lane);
                    uint32_t sl_hi = __shfl_sync(0xFFFFFFFFu, scl_pack.y, src_lane);
                    uint32_t sh_lo = __shfl_sync(0xFFFFFFFFu, sch_pack.x, src_lane);
                    uint32_t sh_hi = __shfl_sync(0xFFFFFFFFu, sch_pack.y, src_lane);
                    uint32_t sl_w = (tid < 2u) ? sl_lo : sl_hi;
                    uint32_t sh_w = (tid < 2u) ? sh_lo : sh_hi;
                    uint16_t sl16 = static_cast<uint16_t>((tid & 1u) ? (sl_w >> 16) : (sl_w & 0xFFFFu));
                    uint16_t sh16 = static_cast<uint16_t>((tid & 1u) ? (sh_w >> 16) : (sh_w & 0xFFFFu));
                    half2 sl2 = decode_fp8x2_half2(sl16);
                    half2 sh2 = decode_fp8x2_half2(sh16);
                    half2 hsl0 = __half2half2(sl2.x), hsl1 = __half2half2(sl2.y);
                    half2 hsh0 = __half2half2(sh2.x), hsh1 = __half2half2(sh2.y);
                    uint32_t bl[8], bh[8];
                    e2m1x8_to_f16x2_scaled(wl.x, hsl0, bl[0], bl[1], bl[2], bl[3]);
                    e2m1x8_to_f16x2_scaled(wl.y, hsl0, bl[4], bl[5], bl[6], bl[7]);
                    e2m1x8_to_f16x2_scaled(wh.x, hsh0, bh[0], bh[1], bh[2], bh[3]);
                    e2m1x8_to_f16x2_scaled(wh.y, hsh0, bh[4], bh[5], bh[6], bh[7]);
                    #pragma unroll
                    for (uint32_t mg = 0u; mg < MG; ++mg) {
                        const uint4* ap0 = reinterpret_cast<const uint4*>(ar0[mg] + base);
                        uint4 a0_0 = ok0[mg] ? ap0[0] : zero4;
                        uint4 a1_0 = (!SKIP_HI && ok1[mg]) ? reinterpret_cast<const uint4*>(ar1[mg] + base)[0] : zero4;
                        st_mma_16x16x16_f16(c[mg], a0_0.x, a1_0.x, a0_0.y, a1_0.y, bl[0], bl[1], bh[0], bh[1]);
                        st_mma_16x16x16_f16(c[mg], a0_0.z, a1_0.z, a0_0.w, a1_0.w, bl[2], bl[3], bh[2], bh[3]);
                        uint4 a0_1 = ok0[mg] ? ap0[1] : zero4;
                        uint4 a1_1 = (!SKIP_HI && ok1[mg]) ? reinterpret_cast<const uint4*>(ar1[mg] + base)[1] : zero4;
                        st_mma_16x16x16_f16(c[mg], a0_1.x, a1_1.x, a0_1.y, a1_1.y, bl[4], bl[5], bh[4], bh[5]);
                        st_mma_16x16x16_f16(c[mg], a0_1.z, a1_1.z, a0_1.w, a1_1.w, bl[6], bl[7], bh[6], bh[7]);
                    }
                    e2m1x8_to_f16x2_scaled(wl.z, hsl1, bl[0], bl[1], bl[2], bl[3]);
                    e2m1x8_to_f16x2_scaled(wl.w, hsl1, bl[4], bl[5], bl[6], bl[7]);
                    e2m1x8_to_f16x2_scaled(wh.z, hsh1, bh[0], bh[1], bh[2], bh[3]);
                    e2m1x8_to_f16x2_scaled(wh.w, hsh1, bh[4], bh[5], bh[6], bh[7]);
                    #pragma unroll
                    for (uint32_t mg = 0u; mg < MG; ++mg) {
                        const uint4* ap0 = reinterpret_cast<const uint4*>(ar0[mg] + base);
                        uint4 a0_2 = ok0[mg] ? ap0[2] : zero4;
                        uint4 a1_2 = (!SKIP_HI && ok1[mg]) ? reinterpret_cast<const uint4*>(ar1[mg] + base)[2] : zero4;
                        st_mma_16x16x16_f16(c[mg], a0_2.x, a1_2.x, a0_2.y, a1_2.y, bl[0], bl[1], bh[0], bh[1]);
                        st_mma_16x16x16_f16(c[mg], a0_2.z, a1_2.z, a0_2.w, a1_2.w, bl[2], bl[3], bh[2], bh[3]);
                        uint4 a0_3 = ok0[mg] ? ap0[3] : zero4;
                        uint4 a1_3 = (!SKIP_HI && ok1[mg]) ? reinterpret_cast<const uint4*>(ar1[mg] + base)[3] : zero4;
                        st_mma_16x16x16_f16(c[mg], a0_3.x, a1_3.x, a0_3.y, a1_3.y, bl[4], bl[5], bh[4], bh[5]);
                        st_mma_16x16x16_f16(c[mg], a0_3.z, a1_3.z, a0_3.w, a1_3.w, bl[6], bl[7], bh[6], bh[7]);
                    }
                }
            }
        } else {
            for (uint32_t k = 0u; k < K; k += 64u) {
                uint32_t base = k + tid * 16u;
                uint2 wl = *reinterpret_cast<const uint2*>(w_lo + (base >> 1));
                uint2 wh = *reinterpret_cast<const uint2*>(w_hi + (base >> 1));
                half2 hsl = __half2half2(decode_fp8x2_half2(static_cast<uint16_t>(s_lo[base >> 4])).x);
                half2 hsh = __half2half2(decode_fp8x2_half2(static_cast<uint16_t>(s_hi[base >> 4])).x);
                uint32_t bl[8], bh[8];
                e2m1x8_to_f16x2_scaled(wl.x, hsl, bl[0], bl[1], bl[2], bl[3]);
                e2m1x8_to_f16x2_scaled(wl.y, hsl, bl[4], bl[5], bl[6], bl[7]);
                e2m1x8_to_f16x2_scaled(wh.x, hsh, bh[0], bh[1], bh[2], bh[3]);
                e2m1x8_to_f16x2_scaled(wh.y, hsh, bh[4], bh[5], bh[6], bh[7]);
                #pragma unroll
                for (uint32_t mg = 0u; mg < MG; ++mg) {
                    const uint4* ap0 = reinterpret_cast<const uint4*>(ar0[mg] + base);
                    uint4 a0_0 = ok0[mg] ? ap0[0] : zero4;
                    uint4 a1_0 = (!SKIP_HI && ok1[mg]) ? reinterpret_cast<const uint4*>(ar1[mg] + base)[0] : zero4;
                    st_mma_16x16x16_f16(c[mg], a0_0.x, a1_0.x, a0_0.y, a1_0.y, bl[0], bl[1], bh[0], bh[1]);
                    st_mma_16x16x16_f16(c[mg], a0_0.z, a1_0.z, a0_0.w, a1_0.w, bl[2], bl[3], bh[2], bh[3]);
                    uint4 a0_1 = ok0[mg] ? ap0[1] : zero4;
                    uint4 a1_1 = (!SKIP_HI && ok1[mg]) ? reinterpret_cast<const uint4*>(ar1[mg] + base)[1] : zero4;
                    st_mma_16x16x16_f16(c[mg], a0_1.x, a1_1.x, a0_1.y, a1_1.y, bl[4], bl[5], bh[4], bh[5]);
                    st_mma_16x16x16_f16(c[mg], a0_1.z, a1_1.z, a0_1.w, a1_1.w, bl[6], bl[7], bh[6], bh[7]);
                }
            }
        }
    } else {
        // MXFP8 / FP8-block128: explicit unrolled 4-step issue (no wl4[4]/wh4[4] dynamic array or if(q==i) select!).
        auto ld_w16 = [](const uint8_t* ptr) -> uint4 {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
            uint64_t policy;
            asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
            uint4 v;
            asm("ld.global.nc.L1::evict_first.L2::128B.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(policy));
            return v;
#else
            return *reinterpret_cast<const uint4*>(ptr);
#endif
        };
        auto pack_fp8x4 = [](uint32_t w, float s, uint32_t& o0, uint32_t& o1) {
            float4 f = decode_fp8x4(w);
            o0 = pack_f16x2_rn(f.x * s, f.y * s);
            o1 = pack_f16x2_rn(f.z * s, f.w * s);
        };
        auto run_step = [&](uint32_t base, const uint4& wl, const uint4& wh, uint32_t sl_c, uint32_t sh_c) {
            float sl = (tag == 3u) ? __uint_as_float(sl_c) : decode_ue8m0(sl_c);
            float sh = (tag == 3u) ? __uint_as_float(sh_c) : decode_ue8m0(sh_c);
            uint32_t bl0, bl1, bl2, bl3, bh0, bh1, bh2, bh3;
            pack_fp8x4(wl.x, sl, bl0, bl1);
            pack_fp8x4(wl.y, sl, bl2, bl3);
            pack_fp8x4(wh.x, sh, bh0, bh1);
            pack_fp8x4(wh.y, sh, bh2, bh3);
            #pragma unroll
            for (uint32_t mg = 0u; mg < MG; ++mg) {
                const uint4* ap0 = reinterpret_cast<const uint4*>(ar0[mg] + base);
                uint4 a0_0 = ok0[mg] ? ap0[0] : zero4;
                uint4 a1_0 = (!SKIP_HI && ok1[mg]) ? reinterpret_cast<const uint4*>(ar1[mg] + base)[0] : zero4;
                st_mma_16x16x16_f16(c[mg], a0_0.x, a1_0.x, a0_0.y, a1_0.y, bl0, bl1, bh0, bh1);
                st_mma_16x16x16_f16(c[mg], a0_0.z, a1_0.z, a0_0.w, a1_0.w, bl2, bl3, bh2, bh3);
            }
            pack_fp8x4(wl.z, sl, bl0, bl1);
            pack_fp8x4(wl.w, sl, bl2, bl3);
            pack_fp8x4(wh.z, sh, bh0, bh1);
            pack_fp8x4(wh.w, sh, bh2, bh3);
            #pragma unroll
            for (uint32_t mg = 0u; mg < MG; ++mg) {
                const uint4* ap0 = reinterpret_cast<const uint4*>(ar0[mg] + base);
                uint4 a0_1 = ok0[mg] ? ap0[1] : zero4;
                uint4 a1_1 = (!SKIP_HI && ok1[mg]) ? reinterpret_cast<const uint4*>(ar1[mg] + base)[1] : zero4;
                st_mma_16x16x16_f16(c[mg], a0_1.x, a1_1.x, a0_1.y, a1_1.y, bl0, bl1, bh0, bh1);
                st_mma_16x16x16_f16(c[mg], a0_1.z, a1_1.z, a0_1.w, a1_1.w, bl2, bl3, bh2, bh3);
            }
        };
        const uint32_t t16 = tid * 16u;
        for (uint32_t k0 = 0u; k0 < K; k0 += 256u) {
            const uint32_t b0 = k0 + t16;
            const uint32_t b1 = b0 + 64u;
            const uint32_t b2 = b0 + 128u;
            const uint32_t b3 = b0 + 192u;
            const bool in1 = (k0 + 64u) < K;
            const bool in2 = (k0 + 128u) < K;
            const bool in3 = (k0 + 192u) < K;
            uint4 wl0 = ld_w16(w_lo + b0);
            uint4 wh0 = ld_w16(w_hi + b0);
            uint4 wl1 = in1 ? ld_w16(w_lo + b1) : zero4;
            uint4 wh1 = in1 ? ld_w16(w_hi + b1) : zero4;
            uint4 wl2 = in2 ? ld_w16(w_lo + b2) : zero4;
            uint4 wh2 = in2 ? ld_w16(w_hi + b2) : zero4;
            uint4 wl3 = in3 ? ld_w16(w_lo + b3) : zero4;
            uint4 wh3 = in3 ? ld_w16(w_hi + b3) : zero4;
            uint32_t sl0 = (tag == 3u) ? reinterpret_cast<const uint32_t*>(s_lo)[b0 >> 7] : static_cast<uint32_t>(s_lo[b0 >> 5]);
            uint32_t sh0 = (tag == 3u) ? reinterpret_cast<const uint32_t*>(s_hi)[b0 >> 7] : static_cast<uint32_t>(s_hi[b0 >> 5]);
            uint32_t sl1 = in1 ? ((tag == 3u) ? reinterpret_cast<const uint32_t*>(s_lo)[b1 >> 7] : static_cast<uint32_t>(s_lo[b1 >> 5])) : 0u;
            uint32_t sh1 = in1 ? ((tag == 3u) ? reinterpret_cast<const uint32_t*>(s_hi)[b1 >> 7] : static_cast<uint32_t>(s_hi[b1 >> 5])) : 0u;
            uint32_t sl2 = in2 ? ((tag == 3u) ? reinterpret_cast<const uint32_t*>(s_lo)[b2 >> 7] : static_cast<uint32_t>(s_lo[b2 >> 5])) : 0u;
            uint32_t sh2 = in2 ? ((tag == 3u) ? reinterpret_cast<const uint32_t*>(s_hi)[b2 >> 7] : static_cast<uint32_t>(s_hi[b2 >> 5])) : 0u;
            uint32_t sl3 = in3 ? ((tag == 3u) ? reinterpret_cast<const uint32_t*>(s_lo)[b3 >> 7] : static_cast<uint32_t>(s_lo[b3 >> 5])) : 0u;
            uint32_t sh3 = in3 ? ((tag == 3u) ? reinterpret_cast<const uint32_t*>(s_hi)[b3 >> 7] : static_cast<uint32_t>(s_hi[b3 >> 5])) : 0u;
            run_step(b0, wl0, wh0, sl0, sh0);
            if (in1) run_step(b1, wl1, wh1, sl1, sh1);
            if (in2) run_step(b2, wl2, wh2, sl2, sh2);
            if (in3) run_step(b3, wl3, wh3, sl3, sh3);
        }
    }
}

#define ST_MOE_PAIRS_M64 64u

template <uint32_t MG, bool SKIP_HI = false>
__device__ __forceinline__ void moe_w13_m64_body(
    __half* __restrict__ mid16, const __half* __restrict__ x16,
    const uint32_t* s_pairs, uint32_t np, uint32_t tag,
    const uint8_t* __restrict__ w_lo, const uint8_t* __restrict__ s_lo,
    const uint8_t* __restrict__ w_hi, const uint8_t* __restrict__ s_hi,
    float osc, float osc_u, uint32_t n0, uint32_t g, uint32_t tid, uint32_t hidden, uint32_t inter,
    float gate_cap, float up_cap
) {
    const __half* ar0[MG];
    const __half* ar1[MG];
    bool ok0[MG], ok1[MG];
    MmaTile16x16 c[MG];
    #pragma unroll
    for (uint32_t mg = 0u; mg < MG; ++mg) {
        uint32_t m0 = 16u * mg + g, m1 = m0 + 8u;
        ok0[mg] = m0 < np; ok1[mg] = !SKIP_HI && (m1 < np);
        ar0[mg] = x16 + static_cast<size_t>(ok0[mg] ? (s_pairs[m0] >> 3) : 0u) * hidden;
        ar1[mg] = x16 + static_cast<size_t>(ok1[mg] ? (s_pairs[m1] >> 3) : 0u) * hidden;
        c[mg] = mma_zero();
    }
    mma_dot_k_mg<MG, SKIP_HI>(tag, ar0, ar1, ok0, ok1, w_lo, s_lo, w_hi, s_hi, hidden, tid, c);
    uint32_t r0 = (n0 >> 1) + tid, r1 = r0 + 4u;
    #pragma unroll
    for (uint32_t mg = 0u; mg < MG; ++mg) {
        if (ok0[mg]) {
            size_t base = static_cast<size_t>(s_pairs[16u * mg + g]) * inter;
            if (r0 < inter) mid16[base + r0] = __float2half_rn(situ_f32(c[mg].v[0] * osc, c[mg].v[1] * osc_u, gate_cap, up_cap));
            if (r1 < inter) mid16[base + r1] = __float2half_rn(situ_f32(c[mg].v[4] * osc, c[mg].v[5] * osc_u, gate_cap, up_cap));
        }
        if (!SKIP_HI && ok1[mg]) {
            size_t base = static_cast<size_t>(s_pairs[16u * mg + g + 8u]) * inter;
            if (r0 < inter) mid16[base + r0] = __float2half_rn(situ_f32(c[mg].v[2] * osc, c[mg].v[3] * osc_u, gate_cap, up_cap));
            if (r1 < inter) mid16[base + r1] = __float2half_rn(situ_f32(c[mg].v[6] * osc, c[mg].v[7] * osc_u, gate_cap, up_cap));
        }
    }
}

extern "C" __global__ void smalltide_moe_w13_grouped_wmma2(
    __half* __restrict__ mid16, const __half* __restrict__ x16, const uint8_t* __restrict__ pool,
    const uint32_t* __restrict__ work, const uint32_t* __restrict__ pairs, uint64_t slab_stride,
    uint32_t hidden, uint32_t inter, float gate_cap, float up_cap
) {
    uint32_t wi = blockIdx.x;
    uint32_t slot = work[wi * 4u], p0 = work[wi * 4u + 1u], np = work[wi * 4u + 2u];
    if (np == 0u) return;
    uint32_t warp = threadIdx.x >> 5, l = threadIdx.x & 31u;
    uint32_t g = l >> 2, tid = l & 3u;
    __shared__ uint32_t s_pairs[ST_MOE_PAIRS];
    if (threadIdx.x < np) s_pairs[threadIdx.x] = pairs[p0 + threadIdx.x];
    __syncthreads();
    uint32_t n0 = (blockIdx.y * (blockDim.x >> 5) + warp) * 16u;
    if (n0 >= 2u * inter) return;
    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    uint32_t tag = hdr->dtype_tag;
    size_t wrow = (tag == 0u) ? (hidden >> 1) : hidden;
    size_t srow = (tag == 0u) ? (hidden >> 4) : (hidden >> 5);
    const uint8_t* w_lo = slab + hdr->w13_weight_offset + (n0 + g) * wrow;
    const uint8_t* s_lo = slab + hdr->w13_scale_offset  + (n0 + g) * srow;
    const uint8_t* w_hi = slab + hdr->w13_weight_offset + (n0 + 8u + g) * wrow;
    const uint8_t* s_hi = slab + hdr->w13_scale_offset  + (n0 + 8u + g) * srow;
    float osc = (tag == 0u) ? hdr->w13_outer_scale : 1.0f;
    float osc_u = (tag == 0u) ? slab_w3_outer(hdr) : 1.0f;
    float gc = slab_plain_swiglu(hdr) ? 0.0f : gate_cap;
    float uc = slab_plain_swiglu(hdr) ? 0.0f : up_cap;
    if (np <= 8u) {
        moe_w13_m64_body<1u, true>(mid16, x16, s_pairs, np, tag, w_lo, s_lo, w_hi, s_hi, osc, osc_u, n0, g, tid, hidden, inter, gc, uc);
    } else {
        moe_w13_m64_body<1u, false>(mid16, x16, s_pairs, np, tag, w_lo, s_lo, w_hi, s_hi, osc, osc_u, n0, g, tid, hidden, inter, gc, uc);
    }
}

// ---------------------------------------------------------------------------
// PTX-staged grouped MoE (m64): 8 warps share double-buffered 64x64 FP16
// activations (128B/row) AND 128-output compressed weights/scales (64B/row)
// via `cp.async.cg.shared.global` with conflict-free XOR swizzling, hardware
// `cvt.rn.f16x2.e2m1x2` / `e4m3x2`, and `mma.m16n8k16` at <= 128 regs
// (2 blocks/SM = 2x occupancy, 64B/row DRAM coalescing, zero global stalls).
// ---------------------------------------------------------------------------
template <uint32_t MG, bool IS_W13>
__device__ __forceinline__ void mma_dot_k_smem_m64(
    uint32_t tag, const __half* __restrict__ x_base, const uint32_t* s_pairs, uint32_t np,
    uint4* s_x, uint4* s_w, uint8_t* s_s, // 16 KB + 16 KB + 2 KB = 34 KB SMEM
    const uint8_t* __restrict__ w_blk, const uint8_t* __restrict__ s_blk,
    size_t wrow, size_t srow, uint32_t n_valid, uint32_t K,
    uint32_t warp, uint32_t g, uint32_t tid, bool active, MmaTile16x16 c[MG]
) {
    const uint32_t n_tiles = (K + 63u) >> 6;
    if (n_tiles == 0u) return;
    const uint32_t rows_m = MG * 16u;
    const uint32_t total_x_u4 = rows_m * 8u; // 8 uint4 (64 halfs = 128B) per row
    const uint32_t out_lo = (warp << 4) + g;
    const uint32_t out_hi = out_lo + 8u;
    const uint32_t u0_c = tid << 1;
    const uint32_t u1_c = u0_c | 1u;

    auto stage_x = [&](uint32_t t, uint32_t buf_x) {
        uint4* dst_buf = s_x + buf_x * 512u;
        const uint32_t k0 = t << 6;
        #pragma unroll
        for (uint32_t u = threadIdx.x; u < total_x_u4; u += 256u) {
            const uint32_t row = u >> 3;
            const uint32_t col_u4 = u & 7u;
            const uint32_t swz = (row << 3) | (col_u4 ^ (row & 7u));
            const bool valid = (row < np) && (k0 + (col_u4 << 3) < K);
            const uint32_t row_idx = valid ? (IS_W13 ? (s_pairs[row] >> 3) : s_pairs[row]) : 0u;
            const uint4* src = reinterpret_cast<const uint4*>(
                x_base + static_cast<size_t>(row_idx) * K + (valid ? (k0 + (col_u4 << 3)) : 0u)
            );
            st_cp_async16_z(dst_buf + swz, src, valid ? 16u : 0u);
        }
    };

    if (tag == 0u) {
        // NVFP4: 64 contiguous weight bytes + 8 scale bytes per output = 128 K-elements (2 tiles!)
        auto stage_w = [&](uint32_t s, uint32_t buf_w) {
            uint4* dst_w = s_w + buf_w * 512u;
            const size_t w_off0 = static_cast<size_t>(s) << 6;
            #pragma unroll
            for (uint32_t u = threadIdx.x; u < 512u; u += 256u) {
                const uint32_t out = u >> 2;
                const uint32_t col_u4 = u & 3u;
                const size_t byte_off = w_off0 + (static_cast<size_t>(col_u4) << 4);
                const bool valid = (out < n_valid) && (byte_off < wrow);
                const uint32_t swz = (out << 2) | (col_u4 ^ (out & 3u));
                const uint8_t* src = w_blk + static_cast<size_t>(valid ? out : 0u) * wrow + (valid ? byte_off : 0u);
                st_cp_async16_z(dst_w + swz, src, valid ? 16u : 0u);
            }
            if (threadIdx.x < 128u) {
                const uint32_t out = threadIdx.x;
                const size_t s_off = static_cast<size_t>(s) << 3;
                uint8_t* dst_s = s_s + buf_w * 1024u + (out << 3);
                if (out < n_valid && s_off + 8u <= srow) {
                    st_cp_async8(dst_s, s_blk + static_cast<size_t>(out) * srow + s_off);
                } else if (out < n_valid && s_off + 4u <= srow) {
                    st_cp_async4(dst_s, s_blk + static_cast<size_t>(out) * srow + s_off);
                }
            }
        };

        stage_x(0u, 0u);
        stage_w(0u, 0u);
        st_cp_async_commit();

        for (uint32_t t = 0u; t < n_tiles; ++t) {
            const uint32_t cur_x = t & 1u;
            const uint32_t cur_w = (t >> 1) & 1u;
            const uint32_t w_half = t & 1u;
            if (w_half == 1u && t + 1u < n_tiles) {
                st_cp_async_wait(1u); // x[t] landed; next w stays in flight during t's MMAs!
            } else {
                st_cp_async_wait(0u);
            }
            __syncthreads();

            if (t + 1u < n_tiles) {
                stage_x(t + 1u, cur_x ^ 1u);
                st_cp_async_commit();
            }
            if (w_half == 0u && t + 2u < n_tiles) {
                stage_w((t >> 1) + 1u, cur_w ^ 1u);
                st_cp_async_commit();
            }
            if (!active) continue;

            const uint4* cur_buf = s_x + cur_x * 512u;
            const uint4* w_buf = s_w + cur_w * 512u;
            const uint8_t* s_buf = s_s + cur_w * 1024u;
            const uint32_t col_u4 = (w_half << 1) | (tid >> 1);
            const uint32_t sub = tid & 1u;
            const uint2 wl = reinterpret_cast<const uint2*>(&w_buf[(out_lo << 2) | (col_u4 ^ (out_lo & 3u))])[sub];
            const uint2 wh = reinterpret_cast<const uint2*>(&w_buf[(out_hi << 2) | (col_u4 ^ (out_hi & 3u))])[sub];
            const half2 hsl = __half2half2(decode_fp8x2_half2(static_cast<uint16_t>(s_buf[(out_lo << 3) | (w_half << 2) | tid])).x);
            const half2 hsh = __half2half2(decode_fp8x2_half2(static_cast<uint16_t>(s_buf[(out_hi << 3) | (w_half << 2) | tid])).x);

            uint32_t bl[4], bh[4];
            e2m1x8_to_f16x2_scaled(wl.x, hsl, bl[0], bl[1], bl[2], bl[3]);
            e2m1x8_to_f16x2_scaled(wh.x, hsh, bh[0], bh[1], bh[2], bh[3]);
            #pragma unroll
            for (uint32_t mg = 0u; mg < MG; ++mg) {
                const uint32_t r0 = mg * 16u + g;
                const uint32_t r1 = r0 + 8u;
                const uint4 a0_0 = cur_buf[(r0 << 3) | (u0_c ^ (r0 & 7u))];
                const uint4 a1_0 = cur_buf[(r1 << 3) | (u0_c ^ (r1 & 7u))];
                st_mma_16x16x16_f16(c[mg], a0_0.x, a1_0.x, a0_0.y, a1_0.y, bl[0], bl[1], bh[0], bh[1]);
                st_mma_16x16x16_f16(c[mg], a0_0.z, a1_0.z, a0_0.w, a1_0.w, bl[2], bl[3], bh[2], bh[3]);
            }
            e2m1x8_to_f16x2_scaled(wl.y, hsl, bl[0], bl[1], bl[2], bl[3]);
            e2m1x8_to_f16x2_scaled(wh.y, hsh, bh[0], bh[1], bh[2], bh[3]);
            #pragma unroll
            for (uint32_t mg = 0u; mg < MG; ++mg) {
                const uint32_t r0 = mg * 16u + g;
                const uint32_t r1 = r0 + 8u;
                const uint4 a0_1 = cur_buf[(r0 << 3) | (u1_c ^ (r0 & 7u))];
                const uint4 a1_1 = cur_buf[(r1 << 3) | (u1_c ^ (r1 & 7u))];
                st_mma_16x16x16_f16(c[mg], a0_1.x, a1_1.x, a0_1.y, a1_1.y, bl[0], bl[1], bh[0], bh[1]);
                st_mma_16x16x16_f16(c[mg], a0_1.z, a1_1.z, a0_1.w, a1_1.w, bl[2], bl[3], bh[2], bh[3]);
            }
        }
    } else {
        // MXFP8: stage 64B/row weights via cp.async + exact FP32 UE8M0 scale multiply!
        auto stage_w8 = [&](uint32_t t, uint32_t buf_w) {
            uint4* dst_w = s_w + buf_w * 512u;
            const size_t w_off0 = static_cast<size_t>(t) << 6;
            #pragma unroll
            for (uint32_t u = threadIdx.x; u < 512u; u += 256u) {
                const uint32_t out = u >> 2;
                const uint32_t col_u4 = u & 3u;
                const size_t byte_off = w_off0 + (static_cast<size_t>(col_u4) << 4);
                const bool valid = (out < n_valid) && (byte_off < wrow);
                const uint32_t swz = (out << 2) | (col_u4 ^ (out & 3u));
                const uint8_t* src = w_blk + static_cast<size_t>(valid ? out : 0u) * wrow + (valid ? byte_off : 0u);
                st_cp_async16_z(dst_w + swz, src, valid ? 16u : 0u);
            }
        };

        stage_x(0u, 0u);
        stage_w8(0u, 0u);
        st_cp_async_commit();

        const uint8_t* s_lo_row = s_blk + static_cast<size_t>(active ? out_lo : 0u) * srow;
        const uint8_t* s_hi_row = s_blk + static_cast<size_t>(active ? out_hi : 0u) * srow;
        for (uint32_t t = 0u; t < n_tiles; ++t) {
            const uint32_t cur = t & 1u;
            st_cp_async_wait(0u);
            __syncthreads();
            if (t + 1u < n_tiles) {
                stage_x(t + 1u, cur ^ 1u);
                stage_w8(t + 1u, cur ^ 1u);
                st_cp_async_commit();
            }
            if (!active) continue;

            const uint4* cur_buf = s_x + cur * 512u;
            const uint4* w_buf = s_w + cur * 512u;
            const uint4 wl = w_buf[(out_lo << 2) | (tid ^ (out_lo & 3u))];
            const uint4 wh = w_buf[(out_hi << 2) | (tid ^ (out_hi & 3u))];
            const uint32_t sb_idx = (t << 1) | (tid >> 1);
            const float sl = (tag == 3u) ? reinterpret_cast<const float*>(s_lo_row)[t >> 1] : decode_ue8m0(s_lo_row[sb_idx]);
            const float sh = (tag == 3u) ? reinterpret_cast<const float*>(s_hi_row)[t >> 1] : decode_ue8m0(s_hi_row[sb_idx]);

            auto pack_one = [](uint32_t w, float s, uint32_t& o0, uint32_t& o1) {
                float4 f = decode_fp8x4(w);
                o0 = pack_f16x2_rn(f.x * s, f.y * s);
                o1 = pack_f16x2_rn(f.z * s, f.w * s);
            };
            uint32_t bl[4], bh[4];
            pack_one(wl.x, sl, bl[0], bl[1]);
            pack_one(wl.y, sl, bl[2], bl[3]);
            pack_one(wh.x, sh, bh[0], bh[1]);
            pack_one(wh.y, sh, bh[2], bh[3]);
            #pragma unroll
            for (uint32_t mg = 0u; mg < MG; ++mg) {
                const uint32_t r0 = mg * 16u + g;
                const uint32_t r1 = r0 + 8u;
                const uint4 a0_0 = cur_buf[(r0 << 3) | (u0_c ^ (r0 & 7u))];
                const uint4 a1_0 = cur_buf[(r1 << 3) | (u0_c ^ (r1 & 7u))];
                st_mma_16x16x16_f16(c[mg], a0_0.x, a1_0.x, a0_0.y, a1_0.y, bl[0], bl[1], bh[0], bh[1]);
                st_mma_16x16x16_f16(c[mg], a0_0.z, a1_0.z, a0_0.w, a1_0.w, bl[2], bl[3], bh[2], bh[3]);
            }
            pack_one(wl.z, sl, bl[0], bl[1]);
            pack_one(wl.w, sl, bl[2], bl[3]);
            pack_one(wh.z, sh, bh[0], bh[1]);
            pack_one(wh.w, sh, bh[2], bh[3]);
            #pragma unroll
            for (uint32_t mg = 0u; mg < MG; ++mg) {
                const uint32_t r0 = mg * 16u + g;
                const uint32_t r1 = r0 + 8u;
                const uint4 a0_1 = cur_buf[(r0 << 3) | (u1_c ^ (r0 & 7u))];
                const uint4 a1_1 = cur_buf[(r1 << 3) | (u1_c ^ (r1 & 7u))];
                st_mma_16x16x16_f16(c[mg], a0_1.x, a1_1.x, a0_1.y, a1_1.y, bl[0], bl[1], bh[0], bh[1]);
                st_mma_16x16x16_f16(c[mg], a0_1.z, a1_1.z, a0_1.w, a1_1.w, bl[2], bl[3], bh[2], bh[3]);
            }
        }
    }
}

template <uint32_t MG>
__device__ __forceinline__ void moe_w13_smem_m64_run(
    __half* __restrict__ mid16, const __half* __restrict__ x16,
    const uint32_t* s_pairs, uint4* s_x, uint4* s_w, uint8_t* s_s, uint32_t np, uint32_t tag,
    const ExpertSlabHeaderGpu* hdr,
    const uint8_t* __restrict__ w_blk, const uint8_t* __restrict__ s_blk,
    size_t wrow, size_t srow, uint32_t n_valid,
    uint32_t n0, uint32_t warp, uint32_t g, uint32_t tid,
    uint32_t hidden, uint32_t inter, float gate_cap, float up_cap, bool active
) {
    MmaTile16x16 c[MG];
    #pragma unroll
    for (uint32_t mg = 0u; mg < MG; ++mg) c[mg] = mma_zero();
    mma_dot_k_smem_m64<MG, true>(tag, x16, s_pairs, np, s_x, s_w, s_s, w_blk, s_blk, wrow, srow, n_valid, hidden, warp, g, tid, active, c);
    if (!active) return;
    const float osc = (tag == 0u) ? hdr->w13_outer_scale : 1.0f;
    const float osc_u = (tag == 0u) ? slab_w3_outer(hdr) : 1.0f;
    const bool plain = slab_plain_swiglu(hdr);
    const float gc = plain ? 0.0f : gate_cap;
    const float uc = plain ? 0.0f : up_cap;
    uint32_t r0 = (n0 >> 1) + tid, r1 = r0 + 4u;
    #pragma unroll
    for (uint32_t mg = 0u; mg < MG; ++mg) {
        uint32_t m0 = 16u * mg + g, m1 = m0 + 8u;
        if (m0 < np) {
            size_t base = static_cast<size_t>(s_pairs[m0]) * inter;
            if (r0 < inter) mid16[base + r0] = __float2half_rn(situ_f32(c[mg].v[0] * osc, c[mg].v[1] * osc_u, gc, uc));
            if (r1 < inter) mid16[base + r1] = __float2half_rn(situ_f32(c[mg].v[4] * osc, c[mg].v[5] * osc_u, gc, uc));
        }
        if (m1 < np) {
            size_t base = static_cast<size_t>(s_pairs[m1]) * inter;
            if (r0 < inter) mid16[base + r0] = __float2half_rn(situ_f32(c[mg].v[2] * osc, c[mg].v[3] * osc_u, gc, uc));
            if (r1 < inter) mid16[base + r1] = __float2half_rn(situ_f32(c[mg].v[6] * osc, c[mg].v[7] * osc_u, gc, uc));
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_moe_w13_grouped_wmma_m64(
    __half* __restrict__ mid16, const __half* __restrict__ x16, const uint8_t* __restrict__ pool,
    const uint32_t* __restrict__ work, const uint32_t* __restrict__ pairs, uint64_t slab_stride,
    uint32_t hidden, uint32_t inter, float gate_cap, float up_cap
) {
    uint32_t wi = blockIdx.x;
    uint32_t slot = work[wi * 4u], p0 = work[wi * 4u + 1u], np = work[wi * 4u + 2u];
    if (np == 0u) return;
    uint32_t warp = threadIdx.x >> 5, l = threadIdx.x & 31u;
    uint32_t g = l >> 2, tid = l & 3u;
    __shared__ uint32_t s_pairs[ST_MOE_PAIRS_M64];
    __shared__ __align__(16) uint4 s_x[2u * 512u];
    __shared__ __align__(16) uint4 s_w[2u * 512u];
    __shared__ __align__(16) uint8_t s_s[2u * 1024u];
    if (threadIdx.x < np) s_pairs[threadIdx.x] = pairs[p0 + threadIdx.x];
    __syncthreads();
    uint32_t block_n0 = blockIdx.y * 128u;
    uint32_t n_total = 2u * inter;
    uint32_t n_valid = (block_n0 < n_total) ? min(128u, n_total - block_n0) : 0u;
    uint32_t n0 = block_n0 + warp * 16u;
    bool active = (n0 < n_total);
    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    uint32_t tag = hdr->dtype_tag;
    size_t wrow = (tag == 0u) ? (hidden >> 1) : hidden;
    size_t srow = (tag == 0u) ? (hidden >> 4) : (hidden >> 5);
    const uint8_t* w_blk = slab + hdr->w13_weight_offset + static_cast<size_t>(block_n0) * wrow;
    const uint8_t* s_blk = slab + hdr->w13_scale_offset  + static_cast<size_t>(block_n0) * srow;
    if (np <= 16u) {
        moe_w13_smem_m64_run<1u>(mid16, x16, s_pairs, s_x, s_w, s_s, np, tag, hdr, w_blk, s_blk, wrow, srow, n_valid, n0, warp, g, tid, hidden, inter, gate_cap, up_cap, active);
    } else if (np <= 32u) {
        moe_w13_smem_m64_run<2u>(mid16, x16, s_pairs, s_x, s_w, s_s, np, tag, hdr, w_blk, s_blk, wrow, srow, n_valid, n0, warp, g, tid, hidden, inter, gate_cap, up_cap, active);
    } else if (np <= 48u) {
        moe_w13_smem_m64_run<3u>(mid16, x16, s_pairs, s_x, s_w, s_s, np, tag, hdr, w_blk, s_blk, wrow, srow, n_valid, n0, warp, g, tid, hidden, inter, gate_cap, up_cap, active);
    } else {
        moe_w13_smem_m64_run<4u>(mid16, x16, s_pairs, s_x, s_w, s_s, np, tag, hdr, w_blk, s_blk, wrow, srow, n_valid, n0, warp, g, tid, hidden, inter, gate_cap, up_cap, active);
    }
}

template <uint32_t MG, bool SKIP_HI = false>
__device__ __forceinline__ void moe_w2_m64_body(
    float* __restrict__ tmp, const __half* __restrict__ mid16,
    const uint32_t* s_pairs, const float* s_w, uint32_t np, uint32_t tag,
    const uint8_t* __restrict__ w_lo, const uint8_t* __restrict__ s_lo,
    const uint8_t* __restrict__ w_hi, const uint8_t* __restrict__ s_hi,
    float osc, uint32_t n0, uint32_t g, uint32_t tid, uint32_t hidden, uint32_t inter
) {
    const __half* ar0[MG];
    const __half* ar1[MG];
    bool ok0[MG], ok1[MG];
    MmaTile16x16 c[MG];
    #pragma unroll
    for (uint32_t mg = 0u; mg < MG; ++mg) {
        uint32_t m0 = 16u * mg + g, m1 = m0 + 8u;
        ok0[mg] = m0 < np; ok1[mg] = !SKIP_HI && (m1 < np);
        ar0[mg] = mid16 + static_cast<size_t>(ok0[mg] ? s_pairs[m0] : 0u) * inter;
        ar1[mg] = mid16 + static_cast<size_t>(ok1[mg] ? s_pairs[m1] : 0u) * inter;
        c[mg] = mma_zero();
    }
    mma_dot_k_mg<MG, SKIP_HI>(tag, ar0, ar1, ok0, ok1, w_lo, s_lo, w_hi, s_hi, inter, tid, c);
    uint32_t c0 = n0 + tid * 2u, c1 = c0 + 1u, c2 = n0 + 8u + tid * 2u, c3 = c2 + 1u;
    #pragma unroll
    for (uint32_t mg = 0u; mg < MG; ++mg) {
        uint32_t m0 = 16u * mg + g, m1 = m0 + 8u;
        if (ok0[mg]) {
            float mul = osc * s_w[m0];
            float* dst = tmp + static_cast<size_t>(s_pairs[m0]) * hidden;
            if (c0 < hidden) dst[c0] = c[mg].v[0] * mul;
            if (c1 < hidden) dst[c1] = c[mg].v[1] * mul;
            if (c2 < hidden) dst[c2] = c[mg].v[4] * mul;
            if (c3 < hidden) dst[c3] = c[mg].v[5] * mul;
        }
        if (!SKIP_HI && ok1[mg]) {
            float mul = osc * s_w[m1];
            float* dst = tmp + static_cast<size_t>(s_pairs[m1]) * hidden;
            if (c0 < hidden) dst[c0] = c[mg].v[2] * mul;
            if (c1 < hidden) dst[c1] = c[mg].v[3] * mul;
            if (c2 < hidden) dst[c2] = c[mg].v[6] * mul;
            if (c3 < hidden) dst[c3] = c[mg].v[7] * mul;
        }
    }
}

extern "C" __global__ void smalltide_moe_w2_grouped_wmma2(
    float* __restrict__ tmp, const __half* __restrict__ mid16, const uint8_t* __restrict__ pool,
    const uint32_t* __restrict__ work, const uint32_t* __restrict__ pairs, const uint32_t* __restrict__ route,
    uint64_t slab_stride, uint32_t hidden, uint32_t inter
) {
    uint32_t wi = blockIdx.x;
    uint32_t slot = work[wi * 4u], p0 = work[wi * 4u + 1u], np = work[wi * 4u + 2u];
    if (np == 0u) return;
    uint32_t warp = threadIdx.x >> 5, l = threadIdx.x & 31u;
    uint32_t g = l >> 2, tid = l & 3u;
    __shared__ uint32_t s_pairs[ST_MOE_PAIRS];
    __shared__ float s_w[ST_MOE_PAIRS];
    if (threadIdx.x < np) {
        uint32_t pr = pairs[p0 + threadIdx.x];
        s_pairs[threadIdx.x] = pr;
        s_w[threadIdx.x] = (route != nullptr) ? __uint_as_float(route[(pr >> 3) * 16u + 8u + (pr & 7u)]) : 1.0f;
    }
    __syncthreads();
    uint32_t n0 = (blockIdx.y * (blockDim.x >> 5) + warp) * 16u;
    if (n0 >= hidden) return;
    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    uint32_t tag = hdr->dtype_tag;
    size_t wrow = (tag == 0u) ? (inter >> 1) : inter;
    size_t srow = (tag == 0u) ? (inter >> 4) : (inter >> 5);
    const uint8_t* w_lo = slab + hdr->w2_weight_offset + (n0 + g) * wrow;
    const uint8_t* s_lo = slab + hdr->w2_scale_offset  + (n0 + g) * srow;
    const uint8_t* w_hi = slab + hdr->w2_weight_offset + (n0 + 8u + g) * wrow;
    const uint8_t* s_hi = slab + hdr->w2_scale_offset  + (n0 + 8u + g) * srow;
    float osc = (tag == 0u) ? hdr->w2_outer_scale : 1.0f;
    if (np <= 8u) {
        moe_w2_m64_body<1u, true>(tmp, mid16, s_pairs, s_w, np, tag, w_lo, s_lo, w_hi, s_hi, osc, n0, g, tid, hidden, inter);
    } else {
        moe_w2_m64_body<1u, false>(tmp, mid16, s_pairs, s_w, np, tag, w_lo, s_lo, w_hi, s_hi, osc, n0, g, tid, hidden, inter);
    }
}

template <uint32_t MG>
__device__ __forceinline__ void moe_w2_smem_m64_run(
    float* __restrict__ tmp, const __half* __restrict__ mid16,
    const uint32_t* s_pairs, const float* s_w_route, uint4* s_x, uint4* s_w, uint8_t* s_s,
    uint32_t np, uint32_t tag,
    const uint8_t* __restrict__ w_blk, const uint8_t* __restrict__ s_blk,
    size_t wrow, size_t srow, uint32_t n_valid,
    float osc, uint32_t n0, uint32_t warp, uint32_t g, uint32_t tid,
    uint32_t hidden, uint32_t inter, bool active
) {
    MmaTile16x16 c[MG];
    #pragma unroll
    for (uint32_t mg = 0u; mg < MG; ++mg) c[mg] = mma_zero();
    mma_dot_k_smem_m64<MG, false>(tag, mid16, s_pairs, np, s_x, s_w, s_s, w_blk, s_blk, wrow, srow, n_valid, inter, warp, g, tid, active, c);
    if (!active) return;
    uint32_t c0 = n0 + tid * 2u, c1 = c0 + 1u, c2 = n0 + 8u + tid * 2u, c3 = c2 + 1u;
    #pragma unroll
    for (uint32_t mg = 0u; mg < MG; ++mg) {
        uint32_t m0 = 16u * mg + g, m1 = m0 + 8u;
        if (m0 < np) {
            float mul = osc * s_w_route[m0];
            float* dst = tmp + static_cast<size_t>(s_pairs[m0]) * hidden;
            if (c0 < hidden) dst[c0] = c[mg].v[0] * mul;
            if (c1 < hidden) dst[c1] = c[mg].v[1] * mul;
            if (c2 < hidden) dst[c2] = c[mg].v[4] * mul;
            if (c3 < hidden) dst[c3] = c[mg].v[5] * mul;
        }
        if (m1 < np) {
            float mul = osc * s_w_route[m1];
            float* dst = tmp + static_cast<size_t>(s_pairs[m1]) * hidden;
            if (c0 < hidden) dst[c0] = c[mg].v[2] * mul;
            if (c1 < hidden) dst[c1] = c[mg].v[3] * mul;
            if (c2 < hidden) dst[c2] = c[mg].v[6] * mul;
            if (c3 < hidden) dst[c3] = c[mg].v[7] * mul;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_moe_w2_grouped_wmma_m64(
    float* __restrict__ tmp, const __half* __restrict__ mid16, const uint8_t* __restrict__ pool,
    const uint32_t* __restrict__ work, const uint32_t* __restrict__ pairs, const uint32_t* __restrict__ route,
    uint64_t slab_stride, uint32_t hidden, uint32_t inter
) {
    uint32_t wi = blockIdx.x;
    uint32_t slot = work[wi * 4u], p0 = work[wi * 4u + 1u], np = work[wi * 4u + 2u];
    if (np == 0u) return;
    uint32_t warp = threadIdx.x >> 5, l = threadIdx.x & 31u;
    uint32_t g = l >> 2, tid = l & 3u;
    __shared__ uint32_t s_pairs[ST_MOE_PAIRS_M64];
    __shared__ float s_w_route[ST_MOE_PAIRS_M64];
    __shared__ __align__(16) uint4 s_x[2u * 512u];
    __shared__ __align__(16) uint4 s_w[2u * 512u];
    __shared__ __align__(16) uint8_t s_s[2u * 1024u];
    if (threadIdx.x < np) {
        uint32_t pr = pairs[p0 + threadIdx.x];
        s_pairs[threadIdx.x] = pr;
        s_w_route[threadIdx.x] = (route != nullptr) ? __uint_as_float(route[(pr >> 3) * 16u + 8u + (pr & 7u)]) : 1.0f;
    }
    __syncthreads();
    uint32_t block_n0 = blockIdx.y * 128u;
    uint32_t n_valid = (block_n0 < hidden) ? min(128u, hidden - block_n0) : 0u;
    uint32_t n0 = block_n0 + warp * 16u;
    bool active = (n0 < hidden);
    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    uint32_t tag = hdr->dtype_tag;
    size_t wrow = (tag == 0u) ? (inter >> 1) : inter;
    size_t srow = (tag == 0u) ? (inter >> 4) : (inter >> 5);
    const uint8_t* w_blk = slab + hdr->w2_weight_offset + static_cast<size_t>(block_n0) * wrow;
    const uint8_t* s_blk = slab + hdr->w2_scale_offset  + static_cast<size_t>(block_n0) * srow;
    float osc = (tag == 0u) ? hdr->w2_outer_scale : 1.0f;
    if (np <= 16u) {
        moe_w2_smem_m64_run<1u>(tmp, mid16, s_pairs, s_w_route, s_x, s_w, s_s, np, tag, w_blk, s_blk, wrow, srow, n_valid, osc, n0, warp, g, tid, hidden, inter, active);
    } else if (np <= 32u) {
        moe_w2_smem_m64_run<2u>(tmp, mid16, s_pairs, s_w_route, s_x, s_w, s_s, np, tag, w_blk, s_blk, wrow, srow, n_valid, osc, n0, warp, g, tid, hidden, inter, active);
    } else if (np <= 48u) {
        moe_w2_smem_m64_run<3u>(tmp, mid16, s_pairs, s_w_route, s_x, s_w, s_s, np, tag, w_blk, s_blk, wrow, srow, n_valid, osc, n0, warp, g, tid, hidden, inter, active);
    } else {
        moe_w2_smem_m64_run<4u>(tmp, mid16, s_pairs, s_w_route, s_x, s_w, s_s, np, tag, w_blk, s_blk, wrow, srow, n_valid, osc, n0, warp, g, tid, hidden, inter, active);
    }
}

// ---------------------------------------------------------------------------
// 4. Tensor Core FlashAttention Prefill (m16n8k16, register-resident P!)
// ---------------------------------------------------------------------------
#define AW_WARPS 4u

extern "C" __global__ void smalltide_kv_v_tiles_f16(
    uint4* __restrict__ vt16, const uint8_t* __restrict__ v_cache, const float* __restrict__ v_scales,
    uint32_t n_kv_heads, uint32_t max_seq, uint32_t window, uint32_t key_lo, uint32_t key_hi,
    const uint32_t* __restrict__ page_table, uint32_t v_q4
) {
    uint32_t kvh = blockIdx.x, d = threadIdx.x;
    uint32_t k0 = key_lo + blockIdx.y * 16u;
    uint32_t ring0 = (window != 0u) ? (k0 % max_seq) : k0;
    const uint8_t* vb = v_cache + static_cast<size_t>(kvh) * 128u;
    const size_t kv_stride = static_cast<size_t>(n_kv_heads) * 128u;
    __half h[16];
    #pragma unroll
    for (uint32_t r = 0u; r < 16u; ++r) {
        uint32_t kr = k0 + r;
        uint32_t vs = ring0 + r;
        if (window != 0u && vs >= max_seq) vs -= max_seq;
        uint32_t vslot = kv_phys(page_table, vs);
        float v = 0.0f;
        if (kr <= key_hi) {
            const size_t sl = static_cast<size_t>(vslot) * n_kv_heads + kvh;
            float4 vv = (v_q4 != 0u)
                ? kv_load_v_q4(v_cache, v_scales, sl, d >> 2)
                : decode_fp8x4(reinterpret_cast<const uint32_t*>(vb + static_cast<size_t>(vslot) * kv_stride)[d >> 2]);
            uint32_t i = d & 3u;
            v = (i == 0u) ? vv.x : (i == 1u) ? vv.y : (i == 2u) ? vv.z : vv.w;
            if (v_q4 == 0u) v *= v_scales[sl];
        }
        h[r] = __float2half_rn(v);
    }
    uint4* dst = vt16 + ((static_cast<size_t>(ring0 >> 4) * n_kv_heads + kvh) * 128u + d) * 2u;
    const uint4* src = reinterpret_cast<const uint4*>(h);
    dst[0] = src[0];
    dst[1] = src[1];
}

// Shared Tensor Core FlashAttention tile body (used by wmma, wmma_vt, and wmma_split).
template <bool USE_VT, bool IS_SPLIT>
__device__ __forceinline__ void attn_prefill_mma_impl(
    float* __restrict__ out, float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    const float* __restrict__ q, const uint8_t* __restrict__ k_cache,
    const float* __restrict__ k_scales, const uint8_t* __restrict__ v_cache, const float* __restrict__ v_scales,
    const float* __restrict__ rel_table, const float* __restrict__ sinks, uint32_t n_q_heads, uint32_t n_kv_heads,
    uint32_t max_seq, uint32_t window, uint32_t pos0, uint32_t rel_extent, float inv_sqrt_d, uint32_t rows,
    uint32_t num_splits, const uint32_t* __restrict__ page_table, uint32_t v_q4, const uint4* __restrict__ vt16,
    uint32_t sp_in
) {
    const float LOG2E = 1.4426950408889634f;
    uint32_t kvh = blockIdx.x;
    uint32_t gqa = n_q_heads / n_kv_heads;
    uint32_t qh0 = kvh * gqa;
    uint32_t nq = rows * gqa;
    uint32_t q_base = blockIdx.y * 16u;
    if (q_base >= nq) return;
    uint32_t sp = IS_SPLIT ? sp_in : 0u;
    (void)sp;
    uint32_t warp = threadIdx.x >> 5, l = threadIdx.x & 31u;
    uint32_t g = l >> 2, tid = l & 3u;

    // `s_v` (17 KB) is only live inside the tile loop and `s_o` (33 KB) only during the epilogue;
    // aliasing them keeps static shared memory at ~33.6 KB (< 48 KB limit, 3 CTAs/SM on sm_120).
    __shared__ union {
        __half s_v[AW_WARPS][16][128 + 8];
        float  s_o[AW_WARPS][16][128 + 4];
    } smem;
    __shared__ float s_m[AW_WARPS][16], s_l[AW_WARPS][16];
    __shared__ uint32_t s_t[16], s_qh[16];

    auto qinfo = [&](uint32_t m, uint32_t& t, uint32_t& qh, uint32_t& p, uint32_t& lo) {
        uint32_t qi = min(q_base + m, nq - 1u);
        t = qi / gqa;
        qh = qh0 + qi % gqa;
        p = pos0 + t;
        lo = (window != 0u && p + 1u > window) ? (p + 1u - window) : 0u;
    };
    if (threadIdx.x < 16u) {
        uint32_t t_, qh_, p_, lo_;
        qinfo(threadIdx.x, t_, qh_, p_, lo_);
        s_t[threadIdx.x] = t_;
        s_qh[threadIdx.x] = qh_;
    }
    __syncthreads();

    uint32_t p_first = pos0 + s_t[0];
    uint32_t lo_first = (window != 0u && p_first + 1u > window) ? (p_first + 1u - window) : 0u;
    uint32_t p_last = pos0 + s_t[15];
    uint32_t key_lo = lo_first & ~15u;
    uint32_t key_hi = p_last;
    uint32_t n_tiles = (key_hi - key_lo) / 16u + 1u;
    uint32_t t_begin, t_end;
    if constexpr (IS_SPLIT) {
        uint32_t tiles_per_sp = (n_tiles + num_splits - 1u) / num_splits;
        t_begin = sp * tiles_per_sp + warp;
        t_end = min(n_tiles, sp * tiles_per_sp + tiles_per_sp);
    } else {
        uint32_t tile0 = key_lo / 16u;
        t_begin = (warp + AW_WARPS - (tile0 % AW_WARPS)) % AW_WARPS;
        t_end = n_tiles;
    }

    // Preload Q rows `g` and `g + 8` as packed f16x2 fragments (pre-scaled to log2 domain).
    uint32_t tA0 = s_t[g], qhA0 = s_qh[g];
    uint32_t tA1 = s_t[g + 8u], qhA1 = s_qh[g + 8u];
    bool validA0 = (q_base + g) < nq;
    bool validA1 = (q_base + g + 8u) < nq;
    const float* qrow0 = q + (static_cast<size_t>(tA0) * n_q_heads + qhA0) * 128u;
    const float* qrow1 = q + (static_cast<size_t>(tA1) * n_q_heads + qhA1) * 128u;
    float qs = inv_sqrt_d * LOG2E;
    uint32_t qa0[8], qa1[8], qa2[8], qa3[8];
    #pragma unroll
    for (uint32_t c = 0u; c < 8u; ++c) {
        float4 u0 = validA0 ? *reinterpret_cast<const float4*>(qrow0 + c * 16u + tid * 4u) : make_float4(0, 0, 0, 0);
        float4 u1 = validA1 ? *reinterpret_cast<const float4*>(qrow1 + c * 16u + tid * 4u) : make_float4(0, 0, 0, 0);
        qa0[c] = pack_f16x2_rn(u0.x * qs, u0.y * qs);
        qa2[c] = pack_f16x2_rn(u0.z * qs, u0.w * qs);
        qa1[c] = pack_f16x2_rn(u1.x * qs, u1.y * qs);
        qa3[c] = pack_f16x2_rn(u1.z * qs, u1.w * qs);
    }

    const uint8_t* kb = k_cache + static_cast<size_t>(kvh) * 128u;
    const uint8_t* vb = v_cache + static_cast<size_t>(kvh) * 128u;
    (void)vb;
    const float* ksb = k_scales + kvh;
    const float* vsb = v_scales + kvh;
    const size_t kv_stride = static_cast<size_t>(n_kv_heads) * 128u;

    uint32_t pi0 = pos0 + tA0, pi1 = pos0 + tA1;
    uint32_t loi0 = (window != 0u && pi0 + 1u > window) ? (pi0 + 1u - window) : 0u;
    uint32_t loi1 = (window != 0u && pi1 + 1u > window) ? (pi1 + 1u - window) : 0u;
    const float* rel0 = (rel_table != nullptr) ? (rel_table + (static_cast<size_t>(tA0) * n_q_heads + qhA0) * rel_extent) : nullptr;
    const float* rel1 = (rel_table != nullptr) ? (rel_table + (static_cast<size_t>(tA1) * n_q_heads + qhA1) * rel_extent) : nullptr;

    float m_run0 = -1e30f, l_run0 = 0.0f;
    float m_run1 = -1e30f, l_run1 = 0.0f;
    MmaTile16x16 o[8];
    #pragma unroll
    for (uint32_t c = 0u; c < 8u; ++c) o[c] = mma_zero();

    for (uint32_t tile = t_begin; tile < t_end; tile += AW_WARPS) {
        uint32_t k0 = key_lo + tile * 16u;
        uint32_t ring0 = (window != 0u) ? (k0 % max_seq) : k0;

        // S = Q K^T: keys `k0 + g` (lo) and `k0 + 8 + g` (hi).
        uint32_t kp_lo = k0 + g, kp_hi = k0 + 8u + g;
        bool kin_lo = kp_lo <= key_hi, kin_hi = kp_hi <= key_hi;
        uint32_t ks_lo = ring0 + g; if (window != 0u && ks_lo >= max_seq) ks_lo -= max_seq;
        uint32_t ks_hi = ring0 + 8u + g; if (window != 0u && ks_hi >= max_seq) ks_hi -= max_seq;
        uint32_t slot_lo = kv_phys(page_table, ks_lo);
        uint32_t slot_hi = kv_phys(page_table, ks_hi);

        MmaTile16x16 sacc = mma_zero();
        #pragma unroll
        for (uint32_t c = 0u; c < 8u; ++c) {
            uint32_t kw_lo = kin_lo ? *reinterpret_cast<const uint32_t*>(kb + static_cast<size_t>(slot_lo) * kv_stride + c * 16u + tid * 4u) : 0u;
            uint32_t kw_hi = kin_hi ? *reinterpret_cast<const uint32_t*>(kb + static_cast<size_t>(slot_hi) * kv_stride + c * 16u + tid * 4u) : 0u;
            uint32_t b0l = decode_fp8x2_half2_bits(static_cast<uint16_t>(kw_lo & 0xFFFFu));
            uint32_t b1l = decode_fp8x2_half2_bits(static_cast<uint16_t>(kw_lo >> 16));
            uint32_t b0h = decode_fp8x2_half2_bits(static_cast<uint16_t>(kw_hi & 0xFFFFu));
            uint32_t b1h = decode_fp8x2_half2_bits(static_cast<uint16_t>(kw_hi >> 16));
            st_mma_16x16x16_f16(sacc, qa0[c], qa1[c], qa2[c], qa3[c], b0l, b1l, b0h, b1h);
        }

        // The 4 keys held by this lane in `sacc` (for both row g and row g+8):
        // V scales are folded into the f16 V tile (matching k8v4 range and avoiding FP16 subnormal
        // underflow on small long-context attention weights).
        uint32_t k_off[4] = {tid * 2u, tid * 2u + 1u, 8u + tid * 2u, 8u + tid * 2u + 1u};
        uint32_t kp4[4];
        float ksc4[4];
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            kp4[j] = k0 + k_off[j];
            bool kin = kp4[j] <= key_hi;
            uint32_t ks = ring0 + k_off[j];
            if (window != 0u && ks >= max_seq) ks -= max_seq;
            uint32_t sl = kv_phys(page_table, ks);
            ksc4[j] = kin ? ksb[static_cast<size_t>(sl) * n_kv_heads] : 0.0f;
        }

        // Online softmax for row g -> register-resident P (pa0, pa2).
        float sc0[4];
        bool ok_0[4];
        float raw0[4] = {sacc.v[0], sacc.v[1], sacc.v[4], sacc.v[5]};
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            ok_0[j] = validA0 && (kp4[j] <= key_hi) && (kp4[j] <= pi0) && (kp4[j] >= loi0);
            sc0[j] = -1e30f;
            if (ok_0[j]) {
                uint32_t dist = pi0 - kp4[j];
                float rb = (rel0 != nullptr && dist < rel_extent) ? rel0[dist] * LOG2E : 0.0f;
                sc0[j] = raw0[j] * ksc4[j] + rb;
            }
        }
        float mx0 = fmaxf(fmaxf(sc0[0], sc0[1]), fmaxf(sc0[2], sc0[3]));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 2));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 1));
        float mn0 = fmaxf(m_run0, mx0);
        float al0 = exp2f(m_run0 - mn0);
        float pv0[4];
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) pv0[j] = ok_0[j] ? exp2f(sc0[j] - mn0) : 0.0f;
        l_run0 = l_run0 * al0 + (pv0[0] + pv0[1] + pv0[2] + pv0[3]);
        m_run0 = mn0;
        #pragma unroll
        for (uint32_t c = 0u; c < 8u; ++c) {
            o[c].v[0] *= al0; o[c].v[1] *= al0; o[c].v[4] *= al0; o[c].v[5] *= al0;
        }
        uint32_t pa0 = pack_f16x2_rn(pv0[0], pv0[1]);
        uint32_t pa2 = pack_f16x2_rn(pv0[2], pv0[3]);

        // Online softmax for row g + 8 -> register-resident P (pa1, pa3).
        float sc1[4];
        bool ok_1[4];
        float raw1[4] = {sacc.v[2], sacc.v[3], sacc.v[6], sacc.v[7]};
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            ok_1[j] = validA1 && (kp4[j] <= key_hi) && (kp4[j] <= pi1) && (kp4[j] >= loi1);
            sc1[j] = -1e30f;
            if (ok_1[j]) {
                uint32_t dist = pi1 - kp4[j];
                float rb = (rel1 != nullptr && dist < rel_extent) ? rel1[dist] * LOG2E : 0.0f;
                sc1[j] = raw1[j] * ksc4[j] + rb;
            }
        }
        float mx1 = fmaxf(fmaxf(sc1[0], sc1[1]), fmaxf(sc1[2], sc1[3]));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 1));
        float mn1 = fmaxf(m_run1, mx1);
        float al1 = exp2f(m_run1 - mn1);
        float pv1[4];
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) pv1[j] = ok_1[j] ? exp2f(sc1[j] - mn1) : 0.0f;
        l_run1 = l_run1 * al1 + (pv1[0] + pv1[1] + pv1[2] + pv1[3]);
        m_run1 = mn1;
        #pragma unroll
        for (uint32_t c = 0u; c < 8u; ++c) {
            o[c].v[2] *= al1; o[c].v[3] *= al1; o[c].v[6] *= al1; o[c].v[7] *= al1;
        }
        uint32_t pa1 = pack_f16x2_rn(pv1[0], pv1[1]);
        uint32_t pa3 = pack_f16x2_rn(pv1[2], pv1[3]);

        // O += P V (8 chunks of 16 head dims).
        if constexpr (USE_VT) {
            const uint32_t* vt32 = reinterpret_cast<const uint32_t*>(vt16) + (static_cast<size_t>(ring0 >> 4) * n_kv_heads + kvh) * 1024u;
            #pragma unroll
            for (uint32_t c = 0u; c < 8u; ++c) {
                uint32_t d_lo = c * 16u + g, d_hi = d_lo + 8u;
                uint32_t b0l = vt32[d_lo * 8u + tid],      b1l = vt32[d_lo * 8u + 4u + tid];
                uint32_t b0h = vt32[d_hi * 8u + tid],      b1h = vt32[d_hi * 8u + 4u + tid];
                st_mma_16x16x16_f16(o[c], pa0, pa1, pa2, pa3, b0l, b1l, b0h, b1h);
            }
        } else {
            #pragma unroll
            for (uint32_t r = 0u; r < 16u; ++r) {
                uint32_t kr = k0 + r;
                uint32_t vs = ring0 + r;
                if (window != 0u && vs >= max_seq) vs -= max_seq;
                uint32_t vslot = kv_phys(page_table, vs);
                float4 vv;
                if (kr <= key_hi) {
                    if (v_q4 != 0u) {
                        vv = kv_load_v_q4(v_cache, v_scales, static_cast<size_t>(vslot) * n_kv_heads + kvh, l);
                    } else {
                        float vsc = vsb[static_cast<size_t>(vslot) * n_kv_heads];
                        vv = decode_fp8x4(reinterpret_cast<const uint32_t*>(vb + static_cast<size_t>(vslot) * kv_stride)[l]);
                        vv.x *= vsc; vv.y *= vsc; vv.z *= vsc; vv.w *= vsc;
                    }
                } else {
                    vv = make_float4(0, 0, 0, 0);
                }
                smem.s_v[warp][r][l * 4u + 0u] = __float2half_rn(vv.x);
                smem.s_v[warp][r][l * 4u + 1u] = __float2half_rn(vv.y);
                smem.s_v[warp][r][l * 4u + 2u] = __float2half_rn(vv.z);
                smem.s_v[warp][r][l * 4u + 3u] = __float2half_rn(vv.w);
            }
            st_wave_barrier();
            #pragma unroll
            for (uint32_t c = 0u; c < 8u; ++c) {
                uint32_t d_lo = c * 16u + g, d_hi = d_lo + 8u;
                half2 h0l = __halves2half2(smem.s_v[warp][tid * 2u][d_lo],      smem.s_v[warp][tid * 2u + 1u][d_lo]);
                half2 h1l = __halves2half2(smem.s_v[warp][8u + tid * 2u][d_lo], smem.s_v[warp][8u + tid * 2u + 1u][d_lo]);
                half2 h0h = __halves2half2(smem.s_v[warp][tid * 2u][d_hi],      smem.s_v[warp][tid * 2u + 1u][d_hi]);
                half2 h1h = __halves2half2(smem.s_v[warp][8u + tid * 2u][d_hi], smem.s_v[warp][8u + tid * 2u + 1u][d_hi]);
                uint32_t b0l = *reinterpret_cast<const uint32_t*>(&h0l);
                uint32_t b1l = *reinterpret_cast<const uint32_t*>(&h1l);
                uint32_t b0h = *reinterpret_cast<const uint32_t*>(&h0h);
                uint32_t b1h = *reinterpret_cast<const uint32_t*>(&h1h);
                st_mma_16x16x16_f16(o[c], pa0, pa1, pa2, pa3, b0l, b1l, b0h, b1h);
            }
            st_wave_barrier();
        }
    }

    // Wait for all warps to finish reading `smem.s_v` before reusing the union as `smem.s_o`.
    __syncthreads();

    // Reduce row sums across the 4 threads sharing each row, publish (m, l, O) per warp.
    l_run0 += __shfl_xor_sync(0xFFFFFFFFu, l_run0, 2);
    l_run0 += __shfl_xor_sync(0xFFFFFFFFu, l_run0, 1);
    l_run1 += __shfl_xor_sync(0xFFFFFFFFu, l_run1, 2);
    l_run1 += __shfl_xor_sync(0xFFFFFFFFu, l_run1, 1);
    if (tid == 0u) {
        s_m[warp][g]      = m_run0; s_l[warp][g]      = l_run0;
        s_m[warp][g + 8u] = m_run1; s_l[warp][g + 8u] = l_run1;
    }
    #pragma unroll
    for (uint32_t c = 0u; c < 8u; ++c) {
        uint32_t d0 = c * 16u + tid * 2u;
        uint32_t d2 = c * 16u + 8u + tid * 2u;
        smem.s_o[warp][g][d0]      = o[c].v[0]; smem.s_o[warp][g][d0 + 1u]      = o[c].v[1];
        smem.s_o[warp][g][d2]      = o[c].v[4]; smem.s_o[warp][g][d2 + 1u]      = o[c].v[5];
        smem.s_o[warp][g + 8u][d0] = o[c].v[2]; smem.s_o[warp][g + 8u][d0 + 1u] = o[c].v[3];
        smem.s_o[warp][g + 8u][d2] = o[c].v[6]; smem.s_o[warp][g + 8u][d2 + 1u] = o[c].v[7];
    }
    __syncthreads();

    uint32_t mrow = threadIdx.x >> 3, dpart = (threadIdx.x & 7u) * 16u;
    if (q_base + mrow < nq) {
        uint32_t t, qh, p, lo;
        qinfo(mrow, t, qh, p, lo);
        if constexpr (IS_SPLIT) {
            float mb = -1e30f;
            for (uint32_t w = 0u; w < AW_WARPS; ++w) if (s_l[w][mrow] > 0.0f) mb = fmaxf(mb, s_m[w][mrow]);
            float lb = 0.0f;
            float f[AW_WARPS];
            for (uint32_t w = 0u; w < AW_WARPS; ++w) {
                f[w] = (s_l[w][mrow] > 0.0f) ? exp2f(s_m[w][mrow] - mb) : 0.0f;
                lb += s_l[w][mrow] * f[w];
            }
            size_t pidx = (static_cast<size_t>(t) * n_q_heads + qh) * num_splits + sp;
            if (dpart == 0u) { part_m[pidx] = mb; part_l[pidx] = lb; }
            float* dst = part_o + pidx * 128u + dpart;
            for (uint32_t d = 0u; d < 16u; ++d) {
                float acc = 0.0f;
                for (uint32_t w = 0u; w < AW_WARPS; ++w) acc = fmaf(smem.s_o[w][mrow][dpart + d], f[w], acc);
                dst[d] = acc;
            }
        } else {
            float sink = (sinks != nullptr) ? sinks[static_cast<size_t>(t) * n_q_heads + qh] * LOG2E : -1e30f;
            float mb = sink;
            for (uint32_t w = 0u; w < AW_WARPS; ++w) if (s_l[w][mrow] > 0.0f) mb = fmaxf(mb, s_m[w][mrow]);
            float lb = (sinks != nullptr) ? exp2f(sink - mb) : 0.0f;
            float f[AW_WARPS];
            for (uint32_t w = 0u; w < AW_WARPS; ++w) {
                f[w] = (s_l[w][mrow] > 0.0f) ? exp2f(s_m[w][mrow] - mb) : 0.0f;
                lb += s_l[w][mrow] * f[w];
            }
            float inv = (lb > 1e-30f) ? 1.0f / lb : 0.0f;
            float* dst = out + (static_cast<size_t>(t) * n_q_heads + qh) * 128u + dpart;
            for (uint32_t d = 0u; d < 16u; ++d) {
                float acc = 0.0f;
                for (uint32_t w = 0u; w < AW_WARPS; ++w) acc = fmaf(smem.s_o[w][mrow][dpart + d], f[w], acc);
                dst[d] = acc * inv;
            }
        }
    }
}

extern "C" __global__ void smalltide_attn_prefill_wmma(
    float* __restrict__ out, const float* __restrict__ q, const uint8_t* __restrict__ k_cache,
    const float* __restrict__ k_scales, const uint8_t* __restrict__ v_cache, const float* __restrict__ v_scales,
    const float* __restrict__ rel_table, const float* __restrict__ sinks, uint32_t n_q_heads, uint32_t n_kv_heads,
    uint32_t max_seq, uint32_t window, uint32_t pos0, uint32_t rel_extent, float inv_sqrt_d, uint32_t rows,
    const uint32_t* __restrict__ page_table, uint32_t v_q4
) {
    attn_prefill_mma_impl<false, false>(out, nullptr, nullptr, nullptr, q, k_cache, k_scales, v_cache, v_scales,
        rel_table, sinks, n_q_heads, n_kv_heads, max_seq, window, pos0, rel_extent, inv_sqrt_d, rows, 1u, page_table, v_q4, nullptr, 0u);
}

extern "C" __global__ void smalltide_attn_prefill_wmma_vt(
    float* __restrict__ out, const float* __restrict__ q, const uint8_t* __restrict__ k_cache,
    const float* __restrict__ k_scales, const uint8_t* __restrict__ v_cache, const float* __restrict__ v_scales,
    const float* __restrict__ rel_table, const float* __restrict__ sinks, uint32_t n_q_heads, uint32_t n_kv_heads,
    uint32_t max_seq, uint32_t window, uint32_t pos0, uint32_t rel_extent, float inv_sqrt_d, uint32_t rows,
    const uint32_t* __restrict__ page_table, uint32_t v_q4, const uint4* __restrict__ vt16
) {
    attn_prefill_mma_impl<true, false>(out, nullptr, nullptr, nullptr, q, k_cache, k_scales, v_cache, v_scales,
        rel_table, sinks, n_q_heads, n_kv_heads, max_seq, window, pos0, rel_extent, inv_sqrt_d, rows, 1u, page_table, v_q4, vt16, 0u);
}

extern "C" __global__ void smalltide_attn_prefill_wmma_split(
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    const float* __restrict__ q, const uint8_t* __restrict__ k_cache,
    const float* __restrict__ k_scales, const uint8_t* __restrict__ v_cache, const float* __restrict__ v_scales,
    const float* __restrict__ rel_table, uint32_t n_q_heads, uint32_t n_kv_heads,
    uint32_t max_seq, uint32_t window, uint32_t pos0, uint32_t rel_extent, float inv_sqrt_d, uint32_t rows,
    uint32_t num_splits, const uint32_t* __restrict__ page_table, uint32_t v_q4
) {
    attn_prefill_mma_impl<false, true>(nullptr, part_o, part_m, part_l, q, k_cache, k_scales, v_cache, v_scales,
        rel_table, nullptr, n_q_heads, n_kv_heads, max_seq, window, pos0, rel_extent, inv_sqrt_d, rows, num_splits, page_table, v_q4, nullptr, blockIdx.z);
}

struct AttnSplitSlice {
    float* out;
    const float* q;
    const uint8_t* k_cache;
    const float* k_scales;
    const uint8_t* v_cache;
    const float* v_scales;
    const float* rel_table;
    const float* sinks;
    const uint32_t* page_table;
    uint32_t max_seq;
    uint32_t pos0;
    uint32_t rows;
    uint32_t row_off;
};

struct AttnSplitMultiArgs {
    float* part_o;
    float* part_m;
    float* part_l;
    uint32_t n_q_heads;
    uint32_t n_kv_heads;
    uint32_t window;
    uint32_t rel_extent;
    float inv_sqrt_d;
    uint32_t num_splits;
    uint32_t v_q4;
    uint32_t n_slices;
    uint32_t _pad;
    AttnSplitSlice sl[8];
};

extern "C" __global__ void smalltide_attn_prefill_wmma_split_multi(AttnSplitMultiArgs a) {
    const uint32_t si = blockIdx.z / a.num_splits;
    const uint32_t sp = blockIdx.z - si * a.num_splits;
    if (si >= a.n_slices) return;
    const AttnSplitSlice& s = a.sl[si];
    const size_t p_off = static_cast<size_t>(s.row_off) * a.n_q_heads * a.num_splits;
    attn_prefill_mma_impl<false, true>(
        nullptr,
        a.part_o + p_off * 128u,
        a.part_m + p_off,
        a.part_l + p_off,
        s.q, s.k_cache, s.k_scales, s.v_cache, s.v_scales,
        s.rel_table, nullptr,
        a.n_q_heads, a.n_kv_heads, s.max_seq, a.window, s.pos0, a.rel_extent,
        a.inv_sqrt_d, s.rows, a.num_splits, s.page_table, a.v_q4, nullptr, sp
    );
}

extern "C" __global__ void smalltide_attn_prefill_wmma_reduce_multi(AttnSplitMultiArgs a) {
    const uint32_t si = blockIdx.z;
    if (si >= a.n_slices) return;
    const AttnSplitSlice& s = a.sl[si];
    const uint32_t qh = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
    if (t >= s.rows) return;
    const float LOG2E = 1.4426950408889634f;
    const size_t base = (static_cast<size_t>(s.row_off + t) * a.n_q_heads + qh) * a.num_splits;
    float sink = (s.sinks != nullptr) ? s.sinks[static_cast<size_t>(t) * a.n_q_heads + qh] * LOG2E : -1e30f;
    float mb = sink;
    for (uint32_t sp = 0u; sp < a.num_splits; ++sp) {
        if (a.part_l[base + sp] > 0.0f) mb = fmaxf(mb, a.part_m[base + sp]);
    }
    float lb = (s.sinks != nullptr) ? exp2f(sink - mb) : 0.0f;
    float4 ob = make_float4(0, 0, 0, 0);
    for (uint32_t sp = 0u; sp < a.num_splits; ++sp) {
        float ls = a.part_l[base + sp];
        if (ls > 0.0f) {
            float f = exp2f(a.part_m[base + sp] - mb);
            lb += ls * f;
            float4 ow = reinterpret_cast<const float4*>(a.part_o + (base + sp) * 128u)[lane];
            ob.x = fmaf(ow.x, f, ob.x); ob.y = fmaf(ow.y, f, ob.y);
            ob.z = fmaf(ow.z, f, ob.z); ob.w = fmaf(ow.w, f, ob.w);
        }
    }
    float inv = (lb > 1e-30f) ? (1.0f / lb) : 0.0f;
    reinterpret_cast<float4*>(s.out + (static_cast<size_t>(t) * a.n_q_heads + qh) * 128u)[lane] =
        make_float4(ob.x * inv, ob.y * inv, ob.z * inv, ob.w * inv);
}

extern "C" __global__ void smalltide_attn_prefill_wmma_reduce(
    float* __restrict__ out, const float* __restrict__ part_o, const float* __restrict__ part_m,
    const float* __restrict__ part_l, const float* __restrict__ sinks, const float* __restrict__ gate,
    uint32_t n_q_heads, uint32_t num_splits
) {
    const float LOG2E = 1.4426950408889634f;
    uint32_t qh = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
    size_t base = (static_cast<size_t>(t) * n_q_heads + qh) * num_splits;
    float sink = (sinks != nullptr) ? sinks[static_cast<size_t>(t) * n_q_heads + qh] * LOG2E : -1e30f;
    float mb = sink;
    for (uint32_t s = 0u; s < num_splits; ++s) {
        if (part_l[base + s] > 0.0f) mb = fmaxf(mb, part_m[base + s]);
    }
    float lb = (sinks != nullptr) ? exp2f(sink - mb) : 0.0f;
    float4 ob = make_float4(0, 0, 0, 0);
    for (uint32_t s = 0u; s < num_splits; ++s) {
        float ls = part_l[base + s];
        if (ls > 0.0f) {
            float f = exp2f(part_m[base + s] - mb);
            lb += ls * f;
            float4 ow = reinterpret_cast<const float4*>(part_o + (base + s) * 128u)[lane];
            ob.x = fmaf(ow.x, f, ob.x); ob.y = fmaf(ow.y, f, ob.y);
            ob.z = fmaf(ow.z, f, ob.z); ob.w = fmaf(ow.w, f, ob.w);
        }
    }
    float inv = (lb > 1e-30f) ? (1.0f / lb) : 0.0f;
    float4 o = make_float4(ob.x * inv, ob.y * inv, ob.z * inv, ob.w * inv);
    if (gate != nullptr) {
        float4 gv = reinterpret_cast<const float4*>(gate + (static_cast<size_t>(t) * n_q_heads + qh) * 128u)[lane];
        o.x /= (1.0f + expf(-gv.x));
        o.y /= (1.0f + expf(-gv.y));
        o.z /= (1.0f + expf(-gv.z));
        o.w /= (1.0f + expf(-gv.w));
    }
    reinterpret_cast<float4*>(out + (static_cast<size_t>(t) * n_q_heads + qh) * 128u)[lane] = o;
}

// ---------------------------------------------------------------------------
// 5. Tensor Core FP8 & BF16 GEMMs (prefill & batched decode)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void store_mma_tile_scaled(
    float* __restrict__ y, const float* __restrict__ row_scale,
    uint32_t m_rows, uint32_t n_rows, uint32_t m0, uint32_t n0,
    uint32_t g, uint32_t tid, const MmaTile16x16& c
) {
    uint32_t m_a = m0 + g, m_b = m0 + g + 8u;
    uint32_t c0 = n0 + tid * 2u, c1 = c0 + 1u, c2 = n0 + 8u + tid * 2u, c3 = c2 + 1u;
    float s0 = (row_scale != nullptr && c0 < n_rows) ? row_scale[c0] : 1.0f;
    float s1 = (row_scale != nullptr && c1 < n_rows) ? row_scale[c1] : 1.0f;
    float s2 = (row_scale != nullptr && c2 < n_rows) ? row_scale[c2] : 1.0f;
    float s3 = (row_scale != nullptr && c3 < n_rows) ? row_scale[c3] : 1.0f;
    if (m_a < m_rows) {
        float* yr = y + static_cast<size_t>(m_a) * n_rows;
        if (c0 < n_rows) yr[c0] = c.v[0] * s0;
        if (c1 < n_rows) yr[c1] = c.v[1] * s1;
        if (c2 < n_rows) yr[c2] = c.v[4] * s2;
        if (c3 < n_rows) yr[c3] = c.v[5] * s3;
    }
    if (m_b < m_rows) {
        float* yr = y + static_cast<size_t>(m_b) * n_rows;
        if (c0 < n_rows) yr[c0] = c.v[2] * s0;
        if (c1 < n_rows) yr[c1] = c.v[3] * s1;
        if (c2 < n_rows) yr[c2] = c.v[6] * s2;
        if (c3 < n_rows) yr[c3] = c.v[7] * s3;
    }
}

extern "C" __global__ void smalltide_gemm_fp8_rows_wmma(
    float* __restrict__ y, const float* __restrict__ x, const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scale, uint32_t m_rows, uint32_t n_rows, uint32_t k_cols
) {
    uint32_t warp = threadIdx.x >> 5, l = threadIdx.x & 31u;
    uint32_t g = l >> 2, tid = l & 3u;
    uint32_t m0 = blockIdx.y * 128u + warp * 16u;
    if (m0 >= m_rows) return;
    uint32_t n0 = blockIdx.x * 64u;
    uint32_t m_a = m0 + g, m_b = m0 + g + 8u;
    bool oka = m_a < m_rows, okb = m_b < m_rows;
    const float* xr0 = x + static_cast<size_t>(oka ? m_a : 0u) * k_cols;
    const float* xr1 = x + static_cast<size_t>(okb ? m_b : 0u) * k_cols;
    const uint8_t* wlo[4]; const uint8_t* whi[4];
    bool blo[4], bhi[4];
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        uint32_t nl = n0 + 16u * j + g, nh = nl + 8u;
        blo[j] = nl < n_rows; bhi[j] = nh < n_rows;
        wlo[j] = w_fp8 + static_cast<size_t>(blo[j] ? nl : 0u) * k_cols;
        whi[j] = w_fp8 + static_cast<size_t>(bhi[j] ? nh : 0u) * k_cols;
    }
    MmaTile16x16 c[4];
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) c[j] = mma_zero();
    for (uint32_t k = 0u; k < k_cols; k += 16u) {
        uint32_t kb = k + tid * 4u;
        float4 xa = oka ? *reinterpret_cast<const float4*>(xr0 + kb) : make_float4(0, 0, 0, 0);
        float4 xb = okb ? *reinterpret_cast<const float4*>(xr1 + kb) : make_float4(0, 0, 0, 0);
        uint32_t a0 = pack_f16x2_rn(xa.x, xa.y), a2 = pack_f16x2_rn(xa.z, xa.w);
        uint32_t a1 = pack_f16x2_rn(xb.x, xb.y), a3 = pack_f16x2_rn(xb.z, xb.w);
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            uint32_t wl = blo[j] ? *reinterpret_cast<const uint32_t*>(wlo[j] + kb) : 0u;
            uint32_t wh = bhi[j] ? *reinterpret_cast<const uint32_t*>(whi[j] + kb) : 0u;
            st_mma_16x16x16_f16(c[j], a0, a1, a2, a3,
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wl & 0xFFFFu)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wl >> 16)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wh & 0xFFFFu)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wh >> 16)));
        }
    }
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        store_mma_tile_scaled(y, row_scale, m_rows, n_rows, m0, n0 + 16u * j, g, tid, c[j]);
    }
}

#define ST_GEMM_RG 2u
extern "C" __global__ void smalltide_gemm_fp8_rows_wmma_x16(
    float* __restrict__ y, const __half* __restrict__ x, const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scale, uint32_t m_rows, uint32_t n_rows, uint32_t k_cols
) {
    uint32_t warp = threadIdx.x >> 5, l = threadIdx.x & 31u;
    uint32_t g = l >> 2, tid = l & 3u;
    uint32_t m0 = (blockIdx.y * 2u + warp) * (16u * ST_GEMM_RG);
    if (m0 >= m_rows) return;
    uint32_t n0 = blockIdx.x * 64u;
    if (n0 >= n_rows) return;
    const __half* xr0[ST_GEMM_RG]; const __half* xr1[ST_GEMM_RG];
    bool ok0[ST_GEMM_RG], ok1[ST_GEMM_RG];
    #pragma unroll
    for (uint32_t rg = 0u; rg < ST_GEMM_RG; ++rg) {
        uint32_t ma = m0 + 16u * rg + g, mb = ma + 8u;
        ok0[rg] = ma < m_rows; ok1[rg] = mb < m_rows;
        xr0[rg] = x + static_cast<size_t>(ok0[rg] ? ma : 0u) * k_cols;
        xr1[rg] = x + static_cast<size_t>(ok1[rg] ? mb : 0u) * k_cols;
    }
    const uint8_t* wlo[4]; const uint8_t* whi[4];
    bool blo[4], bhi[4];
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        uint32_t nl = n0 + 16u * j + g, nh = nl + 8u;
        blo[j] = nl < n_rows; bhi[j] = nh < n_rows;
        wlo[j] = w_fp8 + static_cast<size_t>(blo[j] ? nl : 0u) * k_cols;
        whi[j] = w_fp8 + static_cast<size_t>(bhi[j] ? nh : 0u) * k_cols;
    }
    MmaTile16x16 c[ST_GEMM_RG][4];
    #pragma unroll
    for (uint32_t rg = 0u; rg < ST_GEMM_RG; ++rg)
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) c[rg][j] = mma_zero();
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    for (uint32_t k = 0u; k < k_cols; k += 32u) {
        uint32_t kb = k + tid * 8u;
        uint32_t b0l[4], b1l[4], b2l[4], b3l[4], b0h[4], b1h[4], b2h[4], b3h[4];
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            uint2 wl = blo[j] ? *reinterpret_cast<const uint2*>(wlo[j] + kb) : make_uint2(0u, 0u);
            uint2 wh = bhi[j] ? *reinterpret_cast<const uint2*>(whi[j] + kb) : make_uint2(0u, 0u);
            b0l[j] = decode_fp8x2_half2_bits(static_cast<uint16_t>(wl.x & 0xFFFFu));
            b1l[j] = decode_fp8x2_half2_bits(static_cast<uint16_t>(wl.x >> 16));
            b2l[j] = decode_fp8x2_half2_bits(static_cast<uint16_t>(wl.y & 0xFFFFu));
            b3l[j] = decode_fp8x2_half2_bits(static_cast<uint16_t>(wl.y >> 16));
            b0h[j] = decode_fp8x2_half2_bits(static_cast<uint16_t>(wh.x & 0xFFFFu));
            b1h[j] = decode_fp8x2_half2_bits(static_cast<uint16_t>(wh.x >> 16));
            b2h[j] = decode_fp8x2_half2_bits(static_cast<uint16_t>(wh.y & 0xFFFFu));
            b3h[j] = decode_fp8x2_half2_bits(static_cast<uint16_t>(wh.y >> 16));
        }
        #pragma unroll
        for (uint32_t rg = 0u; rg < ST_GEMM_RG; ++rg) {
            uint4 a0 = ok0[rg] ? *reinterpret_cast<const uint4*>(xr0[rg] + kb) : zero4;
            uint4 a1 = ok1[rg] ? *reinterpret_cast<const uint4*>(xr1[rg] + kb) : zero4;
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                st_mma_16x16x16_f16(c[rg][j], a0.x, a1.x, a0.y, a1.y, b0l[j], b1l[j], b0h[j], b1h[j]);
                st_mma_16x16x16_f16(c[rg][j], a0.z, a1.z, a0.w, a1.w, b2l[j], b3l[j], b2h[j], b3h[j]);
            }
        }
    }
    #pragma unroll
    for (uint32_t rg = 0u; rg < ST_GEMM_RG; ++rg)
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j)
            store_mma_tile_scaled(y, row_scale, m_rows, n_rows, m0 + 16u * rg, n0 + 16u * j, g, tid, c[rg][j]);
}

template <uint32_t RG>
__device__ __forceinline__ void gemm_fp8_rows_wmma_x16_mid(
    float* __restrict__ y, const __half* __restrict__ x, const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scale, uint32_t m_rows, uint32_t n_rows, uint32_t k_cols
) {
    uint32_t warp = threadIdx.x >> 5, l = threadIdx.x & 31u;
    uint32_t g = l >> 2, tid = l & 3u;
    uint32_t m0 = blockIdx.y * (16u * RG);
    if (m0 >= m_rows) return;
    uint32_t n0 = (blockIdx.x * 2u + warp) * 16u;
    if (n0 >= n_rows) return;
    uint32_t nl = n0 + g, nh = nl + 8u;
    bool blo = nl < n_rows, bhi = nh < n_rows;
    const uint8_t* wlo = w_fp8 + static_cast<size_t>(blo ? nl : 0u) * k_cols;
    const uint8_t* whi = w_fp8 + static_cast<size_t>(bhi ? nh : 0u) * k_cols;
    const __half* xr0[RG]; const __half* xr1[RG];
    bool ok0[RG], ok1[RG];
    MmaTile16x16 c[RG];
    #pragma unroll
    for (uint32_t rg = 0u; rg < RG; ++rg) {
        uint32_t ma = m0 + 16u * rg + g, mb = ma + 8u;
        ok0[rg] = ma < m_rows; ok1[rg] = mb < m_rows;
        xr0[rg] = x + static_cast<size_t>(ok0[rg] ? ma : 0u) * k_cols;
        xr1[rg] = x + static_cast<size_t>(ok1[rg] ? mb : 0u) * k_cols;
        c[rg] = mma_zero();
    }
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    for (uint32_t k = 0u; k < k_cols; k += 32u) {
        uint32_t kb = k + tid * 8u;
        uint2 wl = blo ? *reinterpret_cast<const uint2*>(wlo + kb) : make_uint2(0u, 0u);
        uint2 wh = bhi ? *reinterpret_cast<const uint2*>(whi + kb) : make_uint2(0u, 0u);
        uint32_t b0l = decode_fp8x2_half2_bits(static_cast<uint16_t>(wl.x & 0xFFFFu));
        uint32_t b1l = decode_fp8x2_half2_bits(static_cast<uint16_t>(wl.x >> 16));
        uint32_t b2l = decode_fp8x2_half2_bits(static_cast<uint16_t>(wl.y & 0xFFFFu));
        uint32_t b3l = decode_fp8x2_half2_bits(static_cast<uint16_t>(wl.y >> 16));
        uint32_t b0h = decode_fp8x2_half2_bits(static_cast<uint16_t>(wh.x & 0xFFFFu));
        uint32_t b1h = decode_fp8x2_half2_bits(static_cast<uint16_t>(wh.x >> 16));
        uint32_t b2h = decode_fp8x2_half2_bits(static_cast<uint16_t>(wh.y & 0xFFFFu));
        uint32_t b3h = decode_fp8x2_half2_bits(static_cast<uint16_t>(wh.y >> 16));
        #pragma unroll
        for (uint32_t rg = 0u; rg < RG; ++rg) {
            uint4 a0 = ok0[rg] ? *reinterpret_cast<const uint4*>(xr0[rg] + kb) : zero4;
            uint4 a1 = ok1[rg] ? *reinterpret_cast<const uint4*>(xr1[rg] + kb) : zero4;
            st_mma_16x16x16_f16(c[rg], a0.x, a1.x, a0.y, a1.y, b0l, b1l, b0h, b1h);
            st_mma_16x16x16_f16(c[rg], a0.z, a1.z, a0.w, a1.w, b2l, b3l, b2h, b3h);
        }
    }
    #pragma unroll
    for (uint32_t rg = 0u; rg < RG; ++rg) {
        store_mma_tile_scaled(y, row_scale, m_rows, n_rows, m0 + 16u * rg, n0, g, tid, c[rg]);
    }
}

extern "C" __global__ void smalltide_gemm_fp8_rows_wmma_x16_m32(
    float* __restrict__ y, const __half* __restrict__ x, const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scale, uint32_t m_rows, uint32_t n_rows, uint32_t k_cols
) { gemm_fp8_rows_wmma_x16_mid<2u>(y, x, w_fp8, row_scale, m_rows, n_rows, k_cols); }

extern "C" __global__ void smalltide_gemm_fp8_rows_wmma_x16_m64(
    float* __restrict__ y, const __half* __restrict__ x, const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scale, uint32_t m_rows, uint32_t n_rows, uint32_t k_cols
) { gemm_fp8_rows_wmma_x16_mid<4u>(y, x, w_fp8, row_scale, m_rows, n_rows, k_cols); }

extern "C" __global__ void smalltide_gemm_fp8_rows_wmma_small(
    float* __restrict__ y, const float* __restrict__ x, const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scale, uint32_t m_rows, uint32_t n_rows, uint32_t k_cols
) {
    uint32_t warp = threadIdx.x >> 5, l = threadIdx.x & 31u;
    uint32_t g = l >> 2, tid = l & 3u;
    uint32_t kw = blockDim.x >> 5;
    uint32_t n0 = blockIdx.x * 16u;
    if (n0 >= n_rows) return;
    bool oka = g < m_rows, okb = (g + 8u) < m_rows;
    const float* xr0 = x + static_cast<size_t>(oka ? g : 0u) * k_cols;
    const float* xr1 = x + static_cast<size_t>(okb ? (g + 8u) : 0u) * k_cols;
    uint32_t n0l = n0 + g, n0h = n0l + 8u;
    bool b0l = n0l < n_rows, b0h = n0h < n_rows;
    const uint8_t* w0l = w_fp8 + static_cast<size_t>(b0l ? n0l : 0u) * k_cols;
    const uint8_t* w0h = w_fp8 + static_cast<size_t>(b0h ? n0h : 0u) * k_cols;
    MmaTile16x16 c0 = mma_zero();
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    if ((k_cols & 63u) == 0u) {
        if (m_rows <= 8u) {
            uint32_t k_step = kw * 64u;
            uint32_t k0 = warp * 64u;
            if (k0 < k_cols) {
                uint32_t kb = k0 + tid * 16u;
                uint4 wl = b0l ? __ldg(reinterpret_cast<const uint4*>(w0l + kb)) : zero4;
                uint4 wh = b0h ? __ldg(reinterpret_cast<const uint4*>(w0h + kb)) : zero4;
                for (uint32_t k = k0; k < k_cols; k += k_step) {
                    uint32_t kn = k + k_step;
                    uint4 wl_n = zero4, wh_n = zero4;
                    if (kn < k_cols) {
                        uint32_t kbn = kn + tid * 16u;
                        wl_n = b0l ? __ldg(reinterpret_cast<const uint4*>(w0l + kbn)) : zero4;
                        wh_n = b0h ? __ldg(reinterpret_cast<const uint4*>(w0h + kbn)) : zero4;
                    }
                    const float4* xp = reinterpret_cast<const float4*>(xr0 + k + tid * 16u);
                    float4 x0 = oka ? __ldg(xp + 0) : make_float4(0, 0, 0, 0);
                    float4 x1 = oka ? __ldg(xp + 1) : make_float4(0, 0, 0, 0);
                    float4 x2 = oka ? __ldg(xp + 2) : make_float4(0, 0, 0, 0);
                    float4 x3 = oka ? __ldg(xp + 3) : make_float4(0, 0, 0, 0);
                    st_mma_16x16x16_f16(c0, pack_f16x2_rn(x0.x, x0.y), 0u, pack_f16x2_rn(x0.z, x0.w), 0u,
                        decode_fp8x2_half2_bits(static_cast<uint16_t>(wl.x & 0xFFFFu)),
                        decode_fp8x2_half2_bits(static_cast<uint16_t>(wl.x >> 16)),
                        decode_fp8x2_half2_bits(static_cast<uint16_t>(wh.x & 0xFFFFu)),
                        decode_fp8x2_half2_bits(static_cast<uint16_t>(wh.x >> 16)));
                    st_mma_16x16x16_f16(c0, pack_f16x2_rn(x1.x, x1.y), 0u, pack_f16x2_rn(x1.z, x1.w), 0u,
                        decode_fp8x2_half2_bits(static_cast<uint16_t>(wl.y & 0xFFFFu)),
                        decode_fp8x2_half2_bits(static_cast<uint16_t>(wl.y >> 16)),
                        decode_fp8x2_half2_bits(static_cast<uint16_t>(wh.y & 0xFFFFu)),
                        decode_fp8x2_half2_bits(static_cast<uint16_t>(wh.y >> 16)));
                    st_mma_16x16x16_f16(c0, pack_f16x2_rn(x2.x, x2.y), 0u, pack_f16x2_rn(x2.z, x2.w), 0u,
                        decode_fp8x2_half2_bits(static_cast<uint16_t>(wl.z & 0xFFFFu)),
                        decode_fp8x2_half2_bits(static_cast<uint16_t>(wl.z >> 16)),
                        decode_fp8x2_half2_bits(static_cast<uint16_t>(wh.z & 0xFFFFu)),
                        decode_fp8x2_half2_bits(static_cast<uint16_t>(wh.z >> 16)));
                    st_mma_16x16x16_f16(c0, pack_f16x2_rn(x3.x, x3.y), 0u, pack_f16x2_rn(x3.z, x3.w), 0u,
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
                if (warp > 0u) s_red[warp][l] = make_float4(c0.v[0], c0.v[1], c0.v[4], c0.v[5]);
                __syncthreads();
                if (warp == 0u) {
                    for (uint32_t w = 1u; w < kw; ++w) {
                        float4 r = s_red[w][l];
                        c0.v[0] += r.x; c0.v[1] += r.y; c0.v[4] += r.z; c0.v[5] += r.w;
                    }
                    store_mma_tile_scaled(y, row_scale, m_rows, n_rows, 0u, n0, g, tid, c0);
                }
            } else {
                store_mma_tile_scaled(y, row_scale, m_rows, n_rows, 0u, n0, g, tid, c0);
            }
            return;
        } else {
            uint32_t k_step = kw * 64u;
            for (uint32_t k = warp * 64u; k < k_cols; k += k_step) {
                uint32_t kb = k + tid * 16u;
                uint4 wl = b0l ? *reinterpret_cast<const uint4*>(w0l + kb) : zero4;
                uint4 wh = b0h ? *reinterpret_cast<const uint4*>(w0h + kb) : zero4;
                const float4* xp0 = reinterpret_cast<const float4*>(xr0 + kb);
                const float4* xp1 = reinterpret_cast<const float4*>(xr1 + kb);
                uint32_t wlw[4] = {wl.x, wl.y, wl.z, wl.w};
                uint32_t whw[4] = {wh.x, wh.y, wh.z, wh.w};
                #pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    float4 xa = oka ? xp0[s] : make_float4(0, 0, 0, 0);
                    float4 xb = okb ? xp1[s] : make_float4(0, 0, 0, 0);
                    st_mma_16x16x16_f16(c0,
                        pack_f16x2_rn(xa.x, xa.y), pack_f16x2_rn(xb.x, xb.y),
                        pack_f16x2_rn(xa.z, xa.w), pack_f16x2_rn(xb.z, xb.w),
                        decode_fp8x2_half2_bits(static_cast<uint16_t>(wlw[s] & 0xFFFFu)),
                        decode_fp8x2_half2_bits(static_cast<uint16_t>(wlw[s] >> 16)),
                        decode_fp8x2_half2_bits(static_cast<uint16_t>(whw[s] & 0xFFFFu)),
                        decode_fp8x2_half2_bits(static_cast<uint16_t>(whw[s] >> 16)));
                }
            }
            if (kw > 1u) {
                __shared__ float4 s_red0[8][32];
                __shared__ float4 s_red1[8][32];
                if (warp > 0u) {
                    s_red0[warp][l] = make_float4(c0.v[0], c0.v[1], c0.v[4], c0.v[5]);
                    s_red1[warp][l] = make_float4(c0.v[2], c0.v[3], c0.v[6], c0.v[7]);
                }
                __syncthreads();
                if (warp == 0u) {
                    for (uint32_t w = 1u; w < kw; ++w) {
                        float4 r0 = s_red0[w][l];
                        float4 r1 = s_red1[w][l];
                        c0.v[0] += r0.x; c0.v[1] += r0.y; c0.v[4] += r0.z; c0.v[5] += r0.w;
                        c0.v[2] += r1.x; c0.v[3] += r1.y; c0.v[6] += r1.z; c0.v[7] += r1.w;
                    }
                    store_mma_tile_scaled(y, row_scale, m_rows, n_rows, 0u, n0, g, tid, c0);
                }
            } else {
                store_mma_tile_scaled(y, row_scale, m_rows, n_rows, 0u, n0, g, tid, c0);
            }
            return;
        }
    } else {
        for (uint32_t k = 0u; k < k_cols; k += 16u) {
            uint32_t kb = k + tid * 4u;
            float4 xa = oka ? *reinterpret_cast<const float4*>(xr0 + kb) : make_float4(0, 0, 0, 0);
            float4 xb = okb ? *reinterpret_cast<const float4*>(xr1 + kb) : make_float4(0, 0, 0, 0);
            uint32_t p0l = b0l ? *reinterpret_cast<const uint32_t*>(w0l + kb) : 0u;
            uint32_t p0h = b0h ? *reinterpret_cast<const uint32_t*>(w0h + kb) : 0u;
            st_mma_16x16x16_f16(c0,
                pack_f16x2_rn(xa.x, xa.y), pack_f16x2_rn(xb.x, xb.y),
                pack_f16x2_rn(xa.z, xa.w), pack_f16x2_rn(xb.z, xb.w),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(p0l & 0xFFFFu)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(p0l >> 16)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(p0h & 0xFFFFu)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(p0h >> 16)));
        }
    }
    store_mma_tile_scaled(y, row_scale, m_rows, n_rows, 0u, n0, g, tid, c0);
}

// High-occupancy N=8 FP8 WMMA kernel for small decode/verify batches (`m_rows <= 16`, `k_cols % 64 == 0`).
// Doubles grid parallelism on 188-SM Blackwell (eliminating wave quantization on N=3072/4096) with
// 2-ahead __ldg weight prefetch, half the register pressure, and 4 KB shared reduction.
extern "C" __global__ __launch_bounds__(256, 4) void smalltide_gemm_fp8_rows_wmma_n8(
    float* __restrict__ y, const float* __restrict__ x, const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scale, uint32_t m_rows, uint32_t n_rows, uint32_t k_cols
) {
    uint32_t warp = threadIdx.x >> 5, l = threadIdx.x & 31u;
    uint32_t g = l >> 2, tid = l & 3u;
    uint32_t kw = blockDim.x >> 5;
    uint32_t n0 = blockIdx.x * 8u;
    if (n0 >= n_rows) return;
    bool oka = g < m_rows;
    bool okb = (g + 8u) < m_rows;
    const float* xr0 = x + static_cast<size_t>(oka ? g : 0u) * k_cols;
    const float* xr1 = x + static_cast<size_t>(okb ? (g + 8u) : 0u) * k_cols;
    uint32_t n0l = n0 + g;
    bool b0l = n0l < n_rows;
    const uint8_t* w0l = w_fp8 + static_cast<size_t>(b0l ? n0l : 0u) * k_cols;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    uint32_t k_step = kw * 64u;
    uint32_t k0 = warp * 64u;
    if (k0 < k_cols) {
        uint4 w0 = b0l ? __ldg(reinterpret_cast<const uint4*>(w0l + k0 + tid * 16u)) : zero4;
        uint32_t k1 = k0 + k_step;
        uint4 w1 = (b0l && k1 < k_cols) ? __ldg(reinterpret_cast<const uint4*>(w0l + k1 + tid * 16u)) : zero4;
        if (m_rows <= 8u) {
            for (uint32_t k = k0; k < k_cols; k += k_step) {
                uint32_t k2 = k + 2u * k_step;
                uint4 w2 = (b0l && k2 < k_cols) ? __ldg(reinterpret_cast<const uint4*>(w0l + k2 + tid * 16u)) : zero4;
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
            for (uint32_t k = k0; k < k_cols; k += k_step) {
                uint32_t k2 = k + 2u * k_step;
                uint4 w2 = (b0l && k2 < k_cols) ? __ldg(reinterpret_cast<const uint4*>(w0l + k2 + tid * 16u)) : zero4;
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
    uint32_t c0 = n0 + tid * 2u;
    uint32_t c1 = c0 + 1u;
    float sc0 = (c0 < n_rows && row_scale) ? __ldg(row_scale + c0) : 1.0f;
    float sc1 = (c1 < n_rows && row_scale) ? __ldg(row_scale + c1) : 1.0f;
    if (oka) {
        float* yr = y + static_cast<size_t>(g) * n_rows;
        if (c0 < n_rows) yr[c0] = d0 * sc0;
        if (c1 < n_rows) yr[c1] = d1 * sc1;
    }
    if (okb) {
        float* yr = y + static_cast<size_t>(g + 8u) * n_rows;
        if (c0 < n_rows) yr[c0] = d2 * sc0;
        if (c1 < n_rows) yr[c1] = d3 * sc1;
    }
}

extern "C" __global__ void smalltide_gemv_fp8_rows(
    float* __restrict__ y, const float* __restrict__ x, const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scale, uint32_t m_rows, uint32_t n_rows, uint32_t k_cols
) {
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp;
    if (row >= n_rows) return;
    const uint4* wv = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(row) * k_cols);
    uint32_t k16 = k_cols >> 4;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    auto dot16 = [&](uint4 w16, uint32_t c) {
        float4 d0 = decode_fp8x4(w16.x), d1 = decode_fp8x4(w16.y), d2 = decode_fp8x4(w16.z), d3 = decode_fp8x4(w16.w);
        #pragma unroll
        for (uint32_t m = 0u; m < 8u; ++m) {
            if (m < m_rows) {
                const float4* xv = reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * k_cols) + (c << 2);
                float4 x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];
                float a = acc[m];
                a = fmaf(d0.x, x0.x, a); a = fmaf(d0.y, x0.y, a); a = fmaf(d0.z, x0.z, a); a = fmaf(d0.w, x0.w, a);
                a = fmaf(d1.x, x1.x, a); a = fmaf(d1.y, x1.y, a); a = fmaf(d1.z, x1.z, a); a = fmaf(d1.w, x1.w, a);
                a = fmaf(d2.x, x2.x, a); a = fmaf(d2.y, x2.y, a); a = fmaf(d2.z, x2.z, a); a = fmaf(d2.w, x2.w, a);
                a = fmaf(d3.x, x3.x, a); a = fmaf(d3.y, x3.y, a); a = fmaf(d3.z, x3.z, a); a = fmaf(d3.w, x3.w, a);
                acc[m] = a;
            }
        }
    };
    uint32_t c = lane;
    for (; c + 32u < k16; c += 64u) { uint4 wa = wv[c], wb = wv[c + 32u]; dot16(wa, c); dot16(wb, c + 32u); }
    if (c < k16) dot16(wv[c], c);
    float sc = (row_scale != nullptr) ? row_scale[row] : 1.0f;
    #pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) {
        if (m < m_rows) {
            float sum = wave32_sum(acc[m]);
            if (lane == 0u) y[static_cast<size_t>(m) * n_rows + row] = sum * sc;
        }
    }
}

extern "C" __global__ void smalltide_gemv_bf16_rows(
    float* __restrict__ y, const float* __restrict__ x, const uint16_t* __restrict__ w_bf16,
    uint32_t m_rows, uint32_t n_rows, uint32_t k_cols
) {
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp;
    if (row >= n_rows) return;
    const uint4* wv = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(row) * k_cols);
    uint32_t k8 = k_cols >> 3;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    auto dot8 = [&](uint4 w8, uint32_t c) {
        float4 d0 = decode_bf16x4(make_uint2(w8.x, w8.y));
        float4 d1 = decode_bf16x4(make_uint2(w8.z, w8.w));
        #pragma unroll
        for (uint32_t m = 0u; m < 8u; ++m) {
            if (m < m_rows) {
                const float4* xv = reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * k_cols) + (c << 1);
                float4 x0 = xv[0], x1 = xv[1];
                float a = acc[m];
                a = fmaf(d0.x, x0.x, a); a = fmaf(d0.y, x0.y, a); a = fmaf(d0.z, x0.z, a); a = fmaf(d0.w, x0.w, a);
                a = fmaf(d1.x, x1.x, a); a = fmaf(d1.y, x1.y, a); a = fmaf(d1.z, x1.z, a); a = fmaf(d1.w, x1.w, a);
                acc[m] = a;
            }
        }
    };
    uint32_t c = lane;
    for (; c + 32u < k8; c += 64u) { uint4 wa = wv[c], wb = wv[c + 32u]; dot8(wa, c); dot8(wb, c + 32u); }
    if (c < k8) dot8(wv[c], c);
    #pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) {
        if (m < m_rows) {
            float sum = wave32_sum(acc[m]);
            if (lane == 0u) y[static_cast<size_t>(m) * n_rows + row] = sum;
        }
    }
}

extern "C" __global__ void smalltide_gemm_bf16_rows_wmma_small(
    float* __restrict__ y, const float* __restrict__ x, const uint16_t* __restrict__ w_bf16,
    uint32_t m_rows, uint32_t n_rows, uint32_t k_cols
) {
    uint32_t warp = threadIdx.x >> 5, l = threadIdx.x & 31u;
    uint32_t g = l >> 2, tid = l & 3u;
    uint32_t n0 = (blockIdx.x * 8u + warp) * 32u;
    if (n0 >= n_rows) return;
    bool oka = g < m_rows, okb = (g + 8u) < m_rows;
    const float* xr0 = x + static_cast<size_t>(oka ? g : 0u) * k_cols;
    const float* xr1 = x + static_cast<size_t>(okb ? (g + 8u) : 0u) * k_cols;
    uint32_t n0l = n0 + g, n0h = n0l + 8u, n1l = n0 + 16u + g, n1h = n1l + 8u;
    bool b0l = n0l < n_rows, b0h = n0h < n_rows, b1l = n1l < n_rows, b1h = n1h < n_rows;
    const uint16_t* w0l = w_bf16 + static_cast<size_t>(b0l ? n0l : 0u) * k_cols;
    const uint16_t* w0h = w_bf16 + static_cast<size_t>(b0h ? n0h : 0u) * k_cols;
    const uint16_t* w1l = w_bf16 + static_cast<size_t>(b1l ? n1l : 0u) * k_cols;
    const uint16_t* w1h = w_bf16 + static_cast<size_t>(b1h ? n1h : 0u) * k_cols;
    MmaTile16x16 c0 = mma_zero(), c1 = mma_zero();
    for (uint32_t k = 0u; k < k_cols; k += 16u) {
        uint32_t kb = k + tid * 4u;
        float4 xa = oka ? *reinterpret_cast<const float4*>(xr0 + kb) : make_float4(0, 0, 0, 0);
        float4 xb = okb ? *reinterpret_cast<const float4*>(xr1 + kb) : make_float4(0, 0, 0, 0);
        uint32_t a0 = pack_bf16x2_rne(xa.x, xa.y), a2 = pack_bf16x2_rne(xa.z, xa.w);
        uint32_t a1 = pack_bf16x2_rne(xb.x, xb.y), a3 = pack_bf16x2_rne(xb.z, xb.w);
        uint2 p0l = b0l ? *reinterpret_cast<const uint2*>(w0l + kb) : make_uint2(0u, 0u);
        uint2 p0h = b0h ? *reinterpret_cast<const uint2*>(w0h + kb) : make_uint2(0u, 0u);
        uint2 p1l = b1l ? *reinterpret_cast<const uint2*>(w1l + kb) : make_uint2(0u, 0u);
        uint2 p1h = b1h ? *reinterpret_cast<const uint2*>(w1h + kb) : make_uint2(0u, 0u);
        st_mma_16x16x16_bf16(c0, a0, a1, a2, a3, p0l.x, p0l.y, p0h.x, p0h.y);
        st_mma_16x16x16_bf16(c1, a0, a1, a2, a3, p1l.x, p1l.y, p1h.x, p1h.y);
    }
    store_mma_tile_scaled(y, nullptr, m_rows, n_rows, 0u, n0, g, tid, c0);
    store_mma_tile_scaled(y, nullptr, m_rows, n_rows, 0u, n0 + 16u, g, tid, c1);
}

template <uint32_t RG>
__device__ __forceinline__ void gemm_bf16_rows_wmma_mid(
    float* __restrict__ y, const float* __restrict__ x, const uint16_t* __restrict__ w_bf16,
    uint32_t m_rows, uint32_t n_rows, uint32_t k_cols
) {
    uint32_t l = threadIdx.x & 31u;
    uint32_t g = l >> 2, tid = l & 3u;
    uint32_t n0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * 16u;
    if (n0 >= n_rows) return;
    uint32_t nl = n0 + g, nh = nl + 8u;
    bool blo = nl < n_rows, bhi = nh < n_rows;
    const uint16_t* wlo = w_bf16 + static_cast<size_t>(blo ? nl : 0u) * k_cols;
    const uint16_t* whi = w_bf16 + static_cast<size_t>(bhi ? nh : 0u) * k_cols;
    const float* xr0[RG]; const float* xr1[RG];
    bool ok0[RG], ok1[RG];
    MmaTile16x16 c[RG];
    #pragma unroll
    for (uint32_t rg = 0u; rg < RG; ++rg) {
        uint32_t ma = 16u * rg + g, mb = ma + 8u;
        ok0[rg] = ma < m_rows; ok1[rg] = mb < m_rows;
        xr0[rg] = x + static_cast<size_t>(ok0[rg] ? ma : 0u) * k_cols;
        xr1[rg] = x + static_cast<size_t>(ok1[rg] ? mb : 0u) * k_cols;
        c[rg] = mma_zero();
    }
    for (uint32_t k = 0u; k < k_cols; k += 16u) {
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
        store_mma_tile_scaled(y, nullptr, m_rows, n_rows, 16u * rg, n0, g, tid, c[rg]);
    }
}

extern "C" __global__ void smalltide_gemm_bf16_rows_wmma_m32(
    float* __restrict__ y, const float* __restrict__ x, const uint16_t* __restrict__ w_bf16,
    uint32_t m_rows, uint32_t n_rows, uint32_t k_cols
) { gemm_bf16_rows_wmma_mid<2u>(y, x, w_bf16, m_rows, n_rows, k_cols); }

extern "C" __global__ void smalltide_gemm_bf16_rows_wmma_m64(
    float* __restrict__ y, const float* __restrict__ x, const uint16_t* __restrict__ w_bf16,
    uint32_t m_rows, uint32_t n_rows, uint32_t k_cols
) { gemm_bf16_rows_wmma_mid<4u>(y, x, w_bf16, m_rows, n_rows, k_cols); }

// ---------------------------------------------------------------------------
// 6. Speculative Verify Rewind, Parallel Argmax, Logits Filter, GPU Grouping
// ---------------------------------------------------------------------------
extern "C" __global__ void smalltide_sconv_rewind(const uint64_t* __restrict__ entries, uint32_t keep) {
    const uint64_t* e = entries + static_cast<size_t>(blockIdx.x) * 4u;
    const float* hist = reinterpret_cast<const float*>(e[0]);
    float* state = reinterpret_cast<float*>(e[1]);
    uint32_t dim = static_cast<uint32_t>(e[2]);
    uint32_t c = blockIdx.y * blockDim.x + threadIdx.x;
    if (c >= dim) return;
    #pragma unroll
    for (uint32_t i = 0u; i < 3u; ++i) state[static_cast<size_t>(i) * dim + c] = hist[static_cast<size_t>(keep + i) * dim + c];
}

extern "C" __global__ void smalltide_argmax_rows_part(
    float* __restrict__ pval, uint32_t* __restrict__ pidx, const float* __restrict__ x, uint32_t n
) {
    uint32_t r = blockIdx.y;
    const float* row = x + static_cast<size_t>(r) * n;
    uint32_t stride = gridDim.x * blockDim.x;
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    st_pdl_wait();
    float bv = -1e30f;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t i = tid; i < n; i += stride) {
        float v = row[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
        uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8];
    __shared__ uint32_t si[8];
    uint32_t w = threadIdx.x >> 5, l = threadIdx.x & 31u;
    if (l == 0u) { sv[w] = bv; si[w] = bi; }
    __syncthreads();
    if (w == 0u && l == 0u) {
        bv = sv[0]; bi = si[0];
        for (uint32_t k = 1u; k < (blockDim.x >> 5); ++k) {
            if (sv[k] > bv || (sv[k] == bv && si[k] < bi)) { bv = sv[k]; bi = si[k]; }
        }
        size_t o = static_cast<size_t>(r) * gridDim.x + blockIdx.x;
        pval[o] = bv;
        pidx[o] = bi;
    }
}

extern "C" __global__ void smalltide_argmax_rows_reduce(
    uint32_t* __restrict__ out, const float* __restrict__ pval, const uint32_t* __restrict__ pidx, uint32_t nparts
) {
    uint32_t r = blockIdx.x, l = threadIdx.x;
    st_pdl_wait();
    size_t base = static_cast<size_t>(r) * nparts;
    float bv = (l < nparts) ? pval[base + l] : -1e30f;
    uint32_t bi = (l < nparts) ? pidx[base + l] : 0xFFFFFFFFu;
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
        uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (l == 0u) out[r] = bi;
}

extern "C" __global__ void smalltide_argmax_rows_reduce_max(
    float* __restrict__ row_max, uint32_t* __restrict__ counts, const float* __restrict__ pval, uint32_t nparts
) {
    uint32_t r = blockIdx.x, l = threadIdx.x;
    st_pdl_wait();
    size_t base = static_cast<size_t>(r) * nparts;
    float bv = (l < nparts) ? pval[base + l] : -1e30f;
    bv = wave32_max(bv);
    if (l == 0u) { row_max[r] = bv; counts[r] = 0u; }
}

extern "C" __global__ void smalltide_logits_filter_rows(
    uint32_t* __restrict__ out_idx, float* __restrict__ out_val, uint32_t* __restrict__ counts,
    const float* __restrict__ row_max, const float* __restrict__ x, uint32_t n, float margin, uint32_t cap
) {
    uint32_t r = blockIdx.y;
    float cutoff = row_max[r] - margin;
    const float* row = x + static_cast<size_t>(r) * n;
    uint32_t base = blockIdx.x * 1024u + threadIdx.x;
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        uint32_t i = base + j * 256u;
        if (i < n) {
            float v = row[i];
            if (v >= cutoff) {
                uint32_t pos = atomicAdd(&counts[r], 1u);
                if (pos < cap) {
                    size_t o = static_cast<size_t>(r) * cap + pos;
                    out_idx[o] = i;
                    out_val[o] = v;
                }
            }
        }
    }
}

extern "C" __global__ void smalltide_argmax_rows(uint32_t* __restrict__ out, const float* __restrict__ x, uint32_t n) {
    const float* row = x + static_cast<size_t>(blockIdx.x) * n;
    float bv = -INFINITY;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        float v = row[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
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
        if (l == 0u) out[blockIdx.x] = bi;
    }
}

extern "C" __global__ void smalltide_moe_group_rows(
    uint32_t* __restrict__ work, uint32_t* __restrict__ pairs, const uint32_t* __restrict__ route,
    const uint32_t* __restrict__ slot_table, uint32_t rows
) {
    if (threadIdx.x != 0u) return;
    uint32_t np_total = rows * 8u;
    uint32_t used = 0u, nw = 0u;
    uint64_t done = 0ull;
    for (uint32_t p = 0u; p < np_total; ++p) {
        if (done & (1ull << p)) continue;
        uint32_t e = route[(p >> 3) * 16u + (p & 7u)];
        uint32_t slot = slot_table[e];
        uint32_t start = used;
        for (uint32_t q = p; q < np_total; ++q) {
            if (!(done & (1ull << q)) && route[(q >> 3) * 16u + (q & 7u)] == e) {
                done |= (1ull << q);
                if (slot != 0xFFFFFFFFu) pairs[used++] = q;
            }
        }
        if (slot != 0xFFFFFFFFu) {
            work[nw * 4u] = slot; work[nw * 4u + 1u] = start; work[nw * 4u + 2u] = used - start; work[nw * 4u + 3u] = 0u;
            ++nw;
        }
    }
    for (; nw < 64u; ++nw) { work[nw * 4u] = 0u; work[nw * 4u + 1u] = 0u; work[nw * 4u + 2u] = 0u; work[nw * 4u + 3u] = 0u; }
}

extern "C" __global__ void smalltide_moe_post_rows(
    float* __restrict__ out, const float* __restrict__ tmp, const uint32_t* __restrict__ slot_table,
    const uint32_t* __restrict__ route, uint32_t hidden
) {
    uint32_t h = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (h >= hidden) return;
    const uint32_t* ids = route + r * 16u;
    const float* wts = reinterpret_cast<const float*>(route + r * 16u + 8u);
    float tot = 0.0f, ex = 0.0f;
    for (uint32_t k = 0u; k < 8u; ++k) {
        tot += wts[k];
        if (slot_table[ids[k]] != 0xFFFFFFFFu) ex += wts[k];
    }
    float renorm = (ex > 1e-8f) ? (tot / ex) : 0.0f;
    float acc = 0.0f;
    for (uint32_t k = 0u; k < 8u; ++k) {
        if (slot_table[ids[k]] != 0xFFFFFFFFu) acc = fmaf(wts[k] * renorm, tmp[(static_cast<size_t>(r) * 8u + k) * hidden + h], acc);
    }
    out[static_cast<size_t>(r) * hidden + h] = acc;
}

extern "C" __global__ void smalltide_gemv_fp8_rows2(
    float* __restrict__ y, const float* __restrict__ x, const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scale, uint32_t m_rows, uint32_t n_rows, uint32_t k_cols
) {
    __shared__ float4 xs[8][128];
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 16u + warp;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint8_t* wr = w_fp8 + static_cast<size_t>(row < n_rows ? row : 0u) * k_cols;
    for (uint32_t k0 = 0u; k0 < k_cols; k0 += 512u) {
        uint32_t tw = min(512u, k_cols - k0) >> 2;
        for (uint32_t i = threadIdx.x; i < m_rows * 128u; i += blockDim.x) {
            uint32_t r = i >> 7, c = i & 127u;
            xs[r][c] = (c < tw) ? reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * k_cols + k0)[c] : make_float4(0, 0, 0, 0);
        }
        __syncthreads();
        uint32_t kk = k0 + lane * 16u;
        if (row < n_rows && kk < k_cols) {
            uint4 w16 = *reinterpret_cast<const uint4*>(wr + kk);
            float4 d0 = decode_fp8x4(w16.x), d1 = decode_fp8x4(w16.y), d2 = decode_fp8x4(w16.z), d3 = decode_fp8x4(w16.w);
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < m_rows) {
                    float4 x0 = xs[m][lane * 4u], x1 = xs[m][lane * 4u + 1u], x2 = xs[m][lane * 4u + 2u], x3 = xs[m][lane * 4u + 3u];
                    float a = acc[m];
                    a = fmaf(d0.x, x0.x, a); a = fmaf(d0.y, x0.y, a); a = fmaf(d0.z, x0.z, a); a = fmaf(d0.w, x0.w, a);
                    a = fmaf(d1.x, x1.x, a); a = fmaf(d1.y, x1.y, a); a = fmaf(d1.z, x1.z, a); a = fmaf(d1.w, x1.w, a);
                    a = fmaf(d2.x, x2.x, a); a = fmaf(d2.y, x2.y, a); a = fmaf(d2.z, x2.z, a); a = fmaf(d2.w, x2.w, a);
                    a = fmaf(d3.x, x3.x, a); a = fmaf(d3.y, x3.y, a); a = fmaf(d3.z, x3.z, a); a = fmaf(d3.w, x3.w, a);
                    acc[m] = a;
                }
            }
        }
        __syncthreads();
    }
    if (row >= n_rows) return;
    float sc = (row_scale != nullptr) ? row_scale[row] : 1.0f;
    #pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) {
        if (m < m_rows) {
            float sum = wave32_sum(acc[m]);
            if (lane == 0u) y[static_cast<size_t>(m) * n_rows + row] = sum * sc;
        }
    }
}

extern "C" __global__ void smalltide_moe_group_rows2(
    uint32_t* __restrict__ work, uint32_t* __restrict__ pairs, const uint32_t* __restrict__ route,
    const uint32_t* __restrict__ slot_table, uint32_t rows
) {
    __shared__ uint32_t s_e[64], s_cnt[64], s_wi[64], s_off[64];
    __shared__ uint32_t s_nw;
    uint32_t p = threadIdx.x, np_total = rows * 8u;
    bool valid = p < np_total;
    uint32_t e = valid ? route[(p >> 3) * 16u + (p & 7u)] : 0xFFFFFFFFu;
    s_e[p] = e;
    __syncthreads();
    uint32_t slot = valid ? slot_table[e] : 0xFFFFFFFFu;
    bool first = valid && slot != 0xFFFFFFFFu;
    for (uint32_t q = 0u; q < p && first; ++q) if (s_e[q] == e) first = false;
    uint32_t cnt = 0u;
    if (first) for (uint32_t q = p; q < np_total; ++q) cnt += (s_e[q] == e) ? 1u : 0u;
    s_cnt[p] = first ? cnt : 0u;
    s_wi[p] = first ? 1u : 0u;
    __syncthreads();
    if (p == 0u) {
        uint32_t wsum = 0u, osum = 0u;
        for (uint32_t q = 0u; q < 64u; ++q) {
            uint32_t f = s_wi[q], c = s_cnt[q];
            s_wi[q] = wsum; s_off[q] = osum;
            wsum += f; osum += c;
        }
        s_nw = wsum;
    }
    __syncthreads();
    if (first) {
        uint32_t wi = s_wi[p], off = s_off[p];
        work[wi * 4u] = slot; work[wi * 4u + 1u] = off; work[wi * 4u + 2u] = cnt; work[wi * 4u + 3u] = 0u;
        uint32_t j = 0u;
        for (uint32_t q = p; q < np_total; ++q) if (s_e[q] == e) pairs[off + j++] = q;
    }
    if (p >= s_nw) { work[p * 4u] = 0u; work[p * 4u + 1u] = 0u; work[p * 4u + 2u] = 0u; work[p * 4u + 3u] = 0u; }
}

extern "C" __global__ void smalltide_moe_post_sconv_rows(
    float* __restrict__ cur, const float* __restrict__ ffn_inp, const float* __restrict__ tmp,
    const uint32_t* __restrict__ slot_table, const uint32_t* __restrict__ route, float* __restrict__ state,
    const float* __restrict__ weight, float* __restrict__ hist, uint32_t hidden, uint32_t rows
) {
    // Fast float4 + shared-renorm-weights path for `rows <= 8` and `hidden % 4 == 0`
    // (launched with blockDim.x == 32: 18 blocks for H=2304, zero __syncthreads(), 4x coalesced IO).
    if (rows <= 8u && (hidden & 3u) == 0u && blockDim.x == 32u) {
        __shared__ float s_ew[8][8];
        const uint32_t tid = threadIdx.x;
        if (tid < rows) {
            const uint32_t* ids = route + tid * 16u;
            const float* wts = reinterpret_cast<const float*>(route + tid * 16u + 8u);
            float tot = 0.0f, ex = 0.0f;
            uint32_t ok_mask = 0u;
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                float wk = wts[k];
                tot += wk;
                if (slot_table[ids[k]] != 0xFFFFFFFFu) {
                    ex += wk;
                    ok_mask |= (1u << k);
                }
            }
            float renorm = (ex > 1e-8f) ? (tot / ex) : 0.0f;
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                s_ew[tid][k] = ((ok_mask >> k) & 1u) ? (wts[k] * renorm) : 0.0f;
            }
        }
        __syncwarp();
        const uint32_t h4 = hidden >> 2;
        const uint32_t c4 = blockIdx.x * 32u + tid;
        if (c4 >= h4) return;
        float4* st4 = reinterpret_cast<float4*>(state);
        float4* cur4 = reinterpret_cast<float4*>(cur);
        const float4* ffn4 = reinterpret_cast<const float4*>(ffn_inp);
        const float4* tmp4 = reinterpret_cast<const float4*>(tmp);
        float4* hist4 = reinterpret_cast<float4*>(hist);
        float4 s0 = st4[c4], s1 = st4[h4 + c4], s2 = st4[2u * h4 + c4];
        if (hist4 != nullptr) {
            hist4[c4] = s0; hist4[h4 + c4] = s1; hist4[2u * h4 + c4] = s2;
        }
        const float4* wp = reinterpret_cast<const float4*>(weight) + (c4 << 2);
        const float4 w0 = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3];
        const float k_scale = 0.4472135954999579f;
        for (uint32_t r = 0u; r < rows; ++r) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float4* tr = tmp4 + static_cast<size_t>(r) * 8u * h4 + c4;
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                float wk = s_ew[r][k];
                if (wk != 0.0f) {
                    float4 v = __ldg(tr + static_cast<size_t>(k) * h4);
                    acc.x = fmaf(wk, v.x, acc.x);
                    acc.y = fmaf(wk, v.y, acc.y);
                    acc.z = fmaf(wk, v.z, acc.z);
                    acc.w = fmaf(wk, v.w, acc.w);
                }
            }
            if (hist4 != nullptr) hist4[static_cast<size_t>(3u + r) * h4 + c4] = acc;
            float y0 = (acc.x + fmaf(s0.x, w0.x, fmaf(s1.x, w0.y, fmaf(s2.x, w0.z, acc.x * w0.w)))) * k_scale;
            float y1 = (acc.y + fmaf(s0.y, w1.x, fmaf(s1.y, w1.y, fmaf(s2.y, w1.z, acc.y * w1.w)))) * k_scale;
            float y2 = (acc.z + fmaf(s0.z, w2.x, fmaf(s1.z, w2.y, fmaf(s2.z, w2.z, acc.z * w2.w)))) * k_scale;
            float y3 = (acc.w + fmaf(s0.w, w3.x, fmaf(s1.w, w3.y, fmaf(s2.w, w3.z, acc.w * w3.w)))) * k_scale;
            float4 f = __ldg(ffn4 + static_cast<size_t>(r) * h4 + c4);
            cur4[static_cast<size_t>(r) * h4 + c4] = make_float4(f.x + y0, f.y + y1, f.z + y2, f.w + y3);
            s0 = s1; s1 = s2; s2 = acc;
        }
        st4[c4] = s0; st4[h4 + c4] = s1; st4[2u * h4 + c4] = s2;
        return;
    }
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hidden) return;
    float s0 = state[c], s1 = state[hidden + c], s2 = state[2u * hidden + c];
    if (hist != nullptr) { hist[c] = s0; hist[hidden + c] = s1; hist[2u * hidden + c] = s2; }
    const float4 w = reinterpret_cast<const float4*>(weight)[c];
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint32_t* ids = route + r * 16u;
        const float* wts = reinterpret_cast<const float*>(route + r * 16u + 8u);
        float tot = 0.0f, ex = 0.0f;
        for (uint32_t k = 0u; k < 8u; ++k) {
            tot += wts[k];
            if (slot_table[ids[k]] != 0xFFFFFFFFu) ex += wts[k];
        }
        float renorm = (ex > 1e-8f) ? (tot / ex) : 0.0f;
        float acc = 0.0f;
        for (uint32_t k = 0u; k < 8u; ++k) {
            if (slot_table[ids[k]] != 0xFFFFFFFFu) acc = fmaf(wts[k] * renorm, tmp[(static_cast<size_t>(r) * 8u + k) * hidden + c], acc);
        }
        if (hist != nullptr) hist[static_cast<size_t>(3u + r) * hidden + c] = acc;
        float y = fmaf(s0, w.x, fmaf(s1, w.y, fmaf(s2, w.z, acc * w.w)));
        y = (acc + y) * 0.4472135954999579f;
        cur[static_cast<size_t>(r) * hidden + c] = ffn_inp[static_cast<size_t>(r) * hidden + c] + y;
        s0 = s1; s1 = s2; s2 = acc;
    }
    state[c] = s0; state[hidden + c] = s1; state[2u * hidden + c] = s2;
}
