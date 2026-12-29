// Tsuki Pure-GPU Backprop-Free Dreaming RL Kernels (O(1) VRAM streaming, zero PCIe logits/act D2H).
//
// 1. tsuki_logits_logp_ent_top64_f32: On-GPU logp[tgt], Shannon entropy, and optional Top-64 sparse softmax.
// 2. tsuki_gemm_ab_f32:               Tiled 16x16 F32 C[M,N] = beta*C + A[M,K] @ B[K,N].
// 3. tsuki_gemm_atb_add_f32:          Tiled 16x16 F32 C[K,N] += A^T[K,M] @ B[M,N].
// 4. tsuki_gemm_abt_scale_add_f32:    Tiled 16x16 F32 C[M,N] = beta*C + alpha*(A[M,K] @ B^T[K,N]) (F32 LoRA & Null-Space!).
// 5. tsuki_bf16_to_f32:               Fast BF16 -> F32 unpack for 1-layer-at-a-time W_o.
// 6. tsuki_prep_xwo_and_dy_f32:       Fused x_wo, x_ga, dy_wo, dy_ga preparation on GPU.
// 7. tsuki_moe_router_dy_f32:         Exact top-8 MoE router alignment dy_rt[M, E] directly from moe_tmp on GPU.

#pragma once

// ---------------------------------------------------------------------------
// 1. On-GPU LogP + Shannon Entropy + Optional Top-64 Sparse Softmax
//    Grid: (rows, 1, 1), Block: 256 threads (8 warps)
// ---------------------------------------------------------------------------
extern "C" __global__ void smalltide_tsuki_logits_logp_ent_top64_f32(
    const float* __restrict__ logits,     // [rows, vocab]
    const uint32_t* __restrict__ targets, // [rows]
    float* __restrict__ out_logp,         // [rows]
    float* __restrict__ out_ent,          // [rows] (may be nullptr)
    uint32_t* __restrict__ out_top_ids,   // [rows, 64] (may be nullptr when need_top64 == 0)
    float* __restrict__ out_top_probs,    // [rows, 64] (may be nullptr when need_top64 == 0)
    float* __restrict__ out_top_logits,   // [rows, 64] (may be nullptr when need_top64 == 0)
    uint32_t rows,
    uint32_t vocab,
    uint32_t need_top64
) {
    uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const float* row = logits + static_cast<size_t>(r) * vocab;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;

    __shared__ float s_w[8];

    // Pass 1: exact max
    float mx = -1e30f;
    for (uint32_t i = tid; i < vocab; i += blockDim.x) {
        float v = row[i];
        if (v > mx) mx = v;
    }
    mx = wave32_max(mx);
    if (lane == 0u) s_w[wid] = mx;
    __syncthreads();
    if (wid == 0u) {
        float v = (lane < 8u) ? s_w[lane] : -1e30f;
        v = wave32_max(v);
        if (lane == 0u) s_w[0] = v;
    }
    __syncthreads();
    float row_max = s_w[0];

    // Pass 2: sum_exp and sum_p_v = sum(exp(v - mx) * (v - mx))
    float se = 0.0f;
    float spv = 0.0f;
    for (uint32_t i = tid; i < vocab; i += blockDim.x) {
        float d = row[i] - row_max;
        float e = expf(d);
        se += e;
        spv = fmaf(e, d, spv);
    }
    se = wave32_sum(se);
    spv = wave32_sum(spv);
    __shared__ float s_se[8];
    __shared__ float s_spv[8];
    if (lane == 0u) {
        s_se[wid] = se;
        s_spv[wid] = spv;
    }
    __syncthreads();
    if (wid == 0u) {
        float a = (lane < 8u) ? s_se[lane] : 0.0f;
        float b = (lane < 8u) ? s_spv[lane] : 0.0f;
        a = wave32_sum(a);
        b = wave32_sum(b);
        if (lane == 0u) {
            s_se[0] = a;
            s_spv[0] = b;
        }
    }
    __syncthreads();

    float sum_exp = fmaxf(s_se[0], 1e-30f);
    float log_z = logf(sum_exp);
    float lse = row_max + log_z;
    if (tid == 0u) {
        uint32_t tgt = targets[r];
        if (tgt >= vocab) tgt = vocab - 1u;
        out_logp[r] = row[tgt] - lse;
        if (out_ent != nullptr) {
            float ent = log_z - (s_spv[0] / sum_exp);
            out_ent[r] = (ent > 0.0f) ? ent : 0.0f;
        }
    }

    if (need_top64 == 0u || out_top_ids == nullptr || out_top_probs == nullptr) return;

    // Pass 3: exact top-64 among tokens with v > row_max - 12.0. An unsure row can have thousands of
    // them, so a histogram of the distance to the max first finds the bin where the count reaches 64.
    // Bins nearer than it (fewer than 64 tokens) are stored first, then that bin; only near-ties inside
    // the last bin (0.047 wide) can be dropped when the buffer of 256 is full.
    __shared__ uint32_t s_cnt;
    __shared__ uint32_t s_ids[256];
    __shared__ float s_vals[256];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_cut;
    s_hist[tid] = 0u;   // blockDim.x == 256
    if (tid == 0u) s_cnt = 0u;
    __syncthreads();

    const float bins_per_logit = 256.0f / 12.0f;
    for (uint32_t i = tid; i < vocab; i += blockDim.x) {
        float d = (row_max - row[i]) * bins_per_logit;
        if (d < 256.0f) atomicAdd(&s_hist[static_cast<uint32_t>(d)], 1u);
    }
    __syncthreads();
    if (tid == 0u) {
        uint32_t cum = 0u, cut = 0u;
        for (; cut < 255u; ++cut) {
            cum += s_hist[cut];
            if (cum >= 64u) break;
        }
        s_cut = cut;
    }
    __syncthreads();
    const uint32_t cut = s_cut;
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        for (uint32_t i = tid; i < vocab; i += blockDim.x) {
            float v = row[i];
            float d = (row_max - v) * bins_per_logit;
            if (!(d < 256.0f)) continue;
            uint32_t bin = static_cast<uint32_t>(d);
            if (pass == 0u ? (bin < cut) : (bin == cut)) {
                uint32_t pos = atomicAdd(&s_cnt, 1u);
                if (pos < 256u) {
                    s_ids[pos] = i;
                    s_vals[pos] = v;
                }
            }
        }
        __syncthreads();
    }

    // Thread 0 selects up to 64 largest candidates (typically 3..40 pass threshold!)
    if (tid == 0u) {
        uint32_t n = (s_cnt < 256u) ? s_cnt : 256u;
        uint32_t k_out = (n < 64u) ? n : 64u;
        // Partial selection sort for top k_out
        for (uint32_t i = 0u; i < k_out; ++i) {
            uint32_t best = i;
            float bv = s_vals[i];
            for (uint32_t j = i + 1u; j < n; ++j) {
                if (s_vals[j] > bv) {
                    bv = s_vals[j];
                    best = j;
                }
            }
            if (best != i) {
                float tv = s_vals[i]; s_vals[i] = s_vals[best]; s_vals[best] = tv;
                uint32_t ti = s_ids[i]; s_ids[i] = s_ids[best]; s_ids[best] = ti;
            }
        }
        uint32_t* dst_i = out_top_ids + static_cast<size_t>(r) * 64u;
        float* dst_p = out_top_probs + static_cast<size_t>(r) * 64u;
        float* dst_l = (out_top_logits != nullptr) ? (out_top_logits + static_cast<size_t>(r) * 64u) : nullptr;
        for (uint32_t i = 0u; i < 64u; ++i) {
            if (i < k_out) {
                dst_i[i] = s_ids[i];
                dst_p[i] = expf(s_vals[i] - lse);
                if (dst_l != nullptr) dst_l[i] = s_vals[i];
            } else {
                dst_i[i] = 0xFFFFFFFFu;
                dst_p[i] = 0.0f;
                if (dst_l != nullptr) dst_l[i] = 0.0f;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Tiled 16x16 F32 GEMM: C[M, N] = beta * C[M, N] + A[M, K] @ B[K, N]
//    Grid: (ceil(N/16), ceil(M/16), 1), Block: (16, 16, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void smalltide_tsuki_gemm_ab_f32(
    float* __restrict__ c,
    const float* __restrict__ a,
    const float* __restrict__ b,
    uint32_t m,
    uint32_t k,
    uint32_t n,
    float beta
) {
    __shared__ float s_a[16][16];
    __shared__ float s_b[16][16];
    uint32_t tx = threadIdx.x & 15u;
    uint32_t ty = threadIdx.x >> 4;
    uint32_t row = blockIdx.y * 16u + ty;
    uint32_t col = blockIdx.x * 16u + tx;
    float acc = 0.0f;
    for (uint32_t t = 0u; t < k; t += 16u) {
        uint32_t ak = t + tx;
        uint32_t bk = t + ty;
        s_a[ty][tx] = (row < m && ak < k) ? a[static_cast<size_t>(row) * k + ak] : 0.0f;
        s_b[ty][tx] = (bk < k && col < n) ? b[static_cast<size_t>(bk) * n + col] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            acc = fmaf(s_a[ty][i], s_b[i][tx], acc);
        }
        __syncthreads();
    }
    if (row < m && col < n) {
        size_t idx = static_cast<size_t>(row) * n + col;
        c[idx] = (beta == 0.0f) ? acc : fmaf(beta, c[idx], acc);
    }
}

// ---------------------------------------------------------------------------
// 3. Tiled 16x16 F32 GEMM: C[K, N] += A^T[K, M] @ B[M, N]
//    Grid: (ceil(N/16), ceil(K/16), 1), Block: (16, 16, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void smalltide_tsuki_gemm_atb_add_f32(
    float* __restrict__ c,
    const float* __restrict__ a,
    const float* __restrict__ b,
    uint32_t m,
    uint32_t k,
    uint32_t n
) {
    __shared__ float s_a[16][16];
    __shared__ float s_b[16][16];
    uint32_t tx = threadIdx.x & 15u;
    uint32_t ty = threadIdx.x >> 4;
    uint32_t row = blockIdx.y * 16u + ty; // in 0..K
    uint32_t col = blockIdx.x * 16u + tx; // in 0..N
    float acc = 0.0f;
    for (uint32_t t = 0u; t < m; t += 16u) {
        uint32_t am = t + tx;
        uint32_t bm = t + ty;
        s_a[ty][tx] = (am < m && row < k) ? a[static_cast<size_t>(am) * k + row] : 0.0f;
        s_b[ty][tx] = (bm < m && col < n) ? b[static_cast<size_t>(bm) * n + col] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            acc = fmaf(s_a[ty][i], s_b[i][tx], acc);
        }
        __syncthreads();
    }
    if (row < k && col < n) {
        c[static_cast<size_t>(row) * n + col] += acc;
    }
}

// ---------------------------------------------------------------------------
// 4. Tiled 16x16 F32 GEMM: C[M, N] = beta * C[M, N] + alpha * (A[M, K] @ B^T[K, N])
//    where B is stored row-major as [N, K]!
//    Powers BOTH F32 Additive LoRA side-branch AND Null-Space projection `X -= (X U0) U0^T`!
//    Grid: (ceil(N/16), ceil(M/16), 1), Block: (16, 16, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void smalltide_tsuki_gemm_abt_scale_add_f32(
    float* __restrict__ c,
    const float* __restrict__ a,
    const float* __restrict__ b,
    uint32_t m,
    uint32_t k,
    uint32_t n,
    float alpha,
    float beta
) {
    __shared__ float s_a[16][16];
    __shared__ float s_b[16][16];
    uint32_t tx = threadIdx.x & 15u;
    uint32_t ty = threadIdx.x >> 4;
    uint32_t row = blockIdx.y * 16u + ty; // in 0..M
    uint32_t col = blockIdx.x * 16u + tx; // in 0..N
    float acc = 0.0f;
    for (uint32_t t = 0u; t < k; t += 16u) {
        uint32_t ak = t + tx;
        uint32_t bk = t + ty;
        // Load A[row, t + tx] and B[col, t + ty] -> s_b[ty][tx]
        s_a[ty][tx] = (row < m && ak < k) ? a[static_cast<size_t>(row) * k + ak] : 0.0f;
        s_b[ty][tx] = (col < n && bk < k) ? b[static_cast<size_t>(col) * k + bk] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            acc = fmaf(s_a[ty][i], s_b[i][tx], acc);
        }
        __syncthreads();
    }
    if (row < m && col < n) {
        size_t idx = static_cast<size_t>(row) * n + col;
        float scaled = alpha * acc;
        c[idx] = (beta == 0.0f) ? scaled : fmaf(beta, c[idx], scaled);
    }
}

// ---------------------------------------------------------------------------
// 5. Fast BF16 -> F32 unpack (for 1-layer-at-a-time GPU W_o)
// ---------------------------------------------------------------------------
extern "C" __global__ void smalltide_tsuki_bf16_to_f32(
    float* __restrict__ out,
    const uint16_t* __restrict__ inp,
    uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t bits = static_cast<uint32_t>(inp[i]) << 16;
    out[i] = __uint_as_float(bits);
}

// 5b. Row-scaled FP8 E4M3FN -> F32 unpack (dream on a live server's FP8 dense weights)
extern "C" __global__ void smalltide_tsuki_fp8_to_f32(
    float* __restrict__ out,
    const uint8_t* __restrict__ w,
    const float* __restrict__ row_scales,
    uint32_t n_rows,
    uint32_t k_cols
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rows * k_cols) return;
    out[i] = decode_fp8_e4m3fn(static_cast<uint32_t>(w[i])) * row_scales[i / k_cols];
}

// ---------------------------------------------------------------------------
// 6. Elementwise helpers:
//    mode 0: out[r, d] = attn[r, d] * sigmoid(gate[r, d]) * (sw ? sw[r] : 1.0)
//    mode 1: out[r, d] = x[r, d] * (sw ? sw[r] : 1.0)
//    mode 2: out[r, d] = g_attn[r, d] * attn[r, d] * sig(gate) * (1 - sig(gate)) * sw[r]
//    mode 3: out[r, d] = dh[r, d] * sconv_lag0[d] * scale * (sw ? sw[r] : 1.0)
//    mode 4/5/6/7: relay helpers (see the branches below)
// ---------------------------------------------------------------------------
extern "C" __global__ void smalltide_tsuki_elem_prep_f32(
    float* __restrict__ out,
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ c,
    const float* __restrict__ row_scale,
    uint32_t rows,
    uint32_t dim,
    float scalar,
    uint32_t mode
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = rows * dim;
    if (idx >= total) return;
    uint32_t r = idx / dim;
    uint32_t d = idx - r * dim;
    float sw = (row_scale != nullptr) ? row_scale[r] : 1.0f;
    if (mode == 0u) {
        float sig = 1.0f / (1.0f + expf(-b[idx]));
        out[idx] = a[idx] * sig * sw;
    } else if (mode == 1u) {
        out[idx] = a[idx] * sw;
    } else if (mode == 2u) {
        float sig = 1.0f / (1.0f + expf(-c[idx]));
        out[idx] = a[idx] * b[idx] * sig * (1.0f - sig) * sw;
    } else if (mode == 3u) {
        out[idx] = a[idx] * b[d] * scalar * sw;
    } else if (mode == 4u) {
        // relay: loop-controller keep path, g * (1 - tanh(forget_raw))
        out[idx] = a[idx] * (1.0f - tanhf(b[idx]));
    } else if (mode == 5u) {
        // relay: loop-controller message path, g * tanh(gain_raw)
        out[idx] = a[idx] * tanhf(b[idx]);
    } else if (mode == 6u) {
        // relay: gate coefficient attn * sig(gate) * (1 - sig(gate)) * sw (stashed, multiplied by g_attn later)
        float sig = 1.0f / (1.0f + expf(-b[idx]));
        out[idx] = a[idx] * sig * (1.0f - sig) * sw;
    } else if (mode == 7u) {
        // mode 7: plain elementwise product
        out[idx] = a[idx] * b[idx] * scalar * sw;
    } else {
        // mode 8: loop-controller gain/forget VJP: a * b * (1 - tanh(c)^2) * scalar * sw
        float th = tanhf(c[idx]);
        out[idx] = a[idx] * b[idx] * (1.0f - th * th) * scalar * sw;
    }
}

// ---------------------------------------------------------------------------
// 7. On-GPU Exact Top-8 MoE Router Alignment: dy_rt[rows, n_exp]
//    Grid: (rows, 1, 1), Block: 256 threads
// ---------------------------------------------------------------------------
extern "C" __global__ void smalltide_tsuki_moe_router_dy_f32(
    float* __restrict__ dy_rt,            // [rows, n_exp] (zeroed by kernel!)
    const float* __restrict__ moe_tmp,    // [rows, 8, H] (weighted w_k * Expert_k(x))
    const uint32_t* __restrict__ route,   // [rows, 16] (ids[0..8], float_bits w[8..16])
    const float* __restrict__ dh_coda,    // [rows, H]
    const float* __restrict__ mlp_sconv,  // [H] lag-0 effective scale
    const float* __restrict__ row_sw,     // [rows] sqrt(w_t)
    uint32_t rows,
    uint32_t h,
    uint32_t n_exp
) {
    uint32_t r = blockIdx.x;
    if (r >= rows) return;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;

    float* out_row = dy_rt + static_cast<size_t>(r) * n_exp;
    for (uint32_t e = tid; e < n_exp; e += blockDim.x) out_row[e] = 0.0f;

    const uint32_t* rt = route + static_cast<size_t>(r) * 16u;
    const float* dh = dh_coda + static_cast<size_t>(r) * h;

    __shared__ float s_align[8];
    __shared__ float s_w[8];
    __shared__ float s_red[8];

    for (uint32_t k = 0u; k < 8u; ++k) {
        float wk = __uint_as_float(rt[8u + k]);
        if (tid == 0u) s_w[k] = wk;
        float dot = 0.0f;
        if (fabsf(wk) >= 1e-8f) {
            float inv_w = 1.0f / wk;
            const float* tmp = moe_tmp + (static_cast<size_t>(r) * 8u + k) * h;
            for (uint32_t d = tid; d < h; d += blockDim.x) {
                dot = fmaf(tmp[d] * inv_w, dh[d] * mlp_sconv[d], dot);
            }
        }
        dot = wave32_sum(dot);
        if (lane == 0u) s_red[wid] = dot;
        __syncthreads();
        if (wid == 0u) {
            float v = (lane < 8u) ? s_red[lane] : 0.0f;
            v = wave32_sum(v);
            if (lane == 0u) s_align[k] = v;
        }
        __syncthreads();
    }

    if (tid == 0u) {
        float w_sum = 0.0f;
        for (uint32_t k = 0u; k < 8u; ++k) w_sum += s_w[k];
        float inv_ws = 1.0f / fmaxf(w_sum, 1e-8f);
        float mean_a = 0.0f;
        for (uint32_t k = 0u; k < 8u; ++k) mean_a += (s_w[k] * inv_ws) * s_align[k];
        float sw = (row_sw != nullptr) ? row_sw[r] : 1.0f;
        for (uint32_t k = 0u; k < 8u; ++k) {
            uint32_t eid = rt[k];
            if (eid < n_exp) {
                out_row[eid] += (s_w[k] * inv_ws) * (s_align[k] - mean_a) * sw;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 8. Frozen-Selection Router: recompute the 8 routing weights for a FIXED expert set.
//    `smalltide_router_topk8_rows` picks the top-8 experts (a discrete, discontinuous choice) and
//    then weights them `sigmoid(logit) * route_scale / sum`. This kernel keeps the weight formula
//    (same expression, same summation order -> bit-identical when the ids are unchanged) but takes
//    the expert ids from a recorded reference pass, so the forward pass becomes a smooth function
//    of any weight perturbation: no Top-8 boundary can flip. This is the same linearization that
//    backprop uses (no gradient flows through the selection itself).
//    Grid: (ceil(rows / 128), 1, 1), Block: 128 threads (one row each)
// ---------------------------------------------------------------------------
extern "C" __global__ void smalltide_tsuki_router_fixed8_rows(
    uint32_t* __restrict__ route,           // [rows, row_stride_words] (ids[0..8], float_bits w[8..16])
    const float* __restrict__ logits,       // [rows, n_exp]
    const uint32_t* __restrict__ fixed_ids, // [rows, 8] in the reference pass's rank order
    float route_scale,
    uint32_t rows,
    uint32_t n_exp,
    uint32_t row_stride_words
) {
    uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const float* lg_row = logits + static_cast<size_t>(row) * n_exp;
    const uint32_t* ids = fixed_ids + static_cast<size_t>(row) * 8u;
    float score[8];
    float sum = 0.0f;
    for (uint32_t k = 0u; k < 8u; ++k) {
        uint32_t e = ids[k];
        if (e >= n_exp) e = n_exp - 1u;
        float lg = lg_row[e];
        float sc = 1.0f / (1.0f + expf(-lg));
        score[k] = sc;
        sum += sc;
    }
    float f = route_scale / (sum + 1e-20f);
    uint32_t* r = route + static_cast<size_t>(row) * row_stride_words;
    for (uint32_t k = 0u; k < 8u; ++k) {
        uint32_t e = ids[k];
        if (e >= n_exp) e = n_exp - 1u;
        r[k] = e;
        r[8u + k] = __float_as_uint(score[k] * f);
    }
}

// ===========================================================================
// 9. Method-B relay (token-local VJP through one layer's MoE along the recorded Top-8 routes)
//
//    Forward of one layer's MoE for a row with normalized input xn:
//        g_raw, u_raw = W13 @ xn            (rows interleaved: 2r = gate, 2r+1 = up)
//        act          = SiTU(g_raw, u_raw)
//        E_k          = W2 @ act
//        moe_out      = sum_k w_k * E_k,    w_k = s_k * route_scale / sum_j s_j,  s_k = sigmoid(logit_k)
//    The relay holds the selected expert ids fixed and differentiates everything else. Given
//    gy = dL/d(moe_out) it returns dL/d(xn) in four launches:
//        9a w13_fwd : raw pre-activations                         gu[P, 2*inter]
//        9b w2t     : v = W2^T gy (tensor cores, transposed tile), alignment a_k = <E_k, gy>,
//                     gu <- w_k * v * dSiTU (in place)
//        9c w13t    : gx_pair = W13^T gu                          gx_pair[P, hidden]
//        9d finish  : sum the 8 pairs + the routing-weight term through the router logits
//    A weight row is packed along its columns, so the transposed products decode a 16 x 128
//    weight tile into shared memory in [n][k] order and feed mma.sync from there.
//    Work descriptors are the forward ones (`[slot, p0, np, 0]` + pairs `row * 8 + k`, <= 16 pairs).
// ===========================================================================
#define TSUKI_ALIGN_STRIDE 16u

extern "C" __global__ void smalltide_tsuki_moe_vjp_w13_fwd(
    float* __restrict__ gu, const float* __restrict__ x, const uint8_t* __restrict__ pool,
    const uint32_t* __restrict__ work, const uint32_t* __restrict__ pairs, uint64_t slab_stride,
    uint32_t hidden, uint32_t inter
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
    uint32_t c0 = n0 + tid * 2u, c2 = n0 + 8u + tid * 2u;
    uint32_t two_i = 2u * inter;
    if (ok0) {
        float* dst = gu + static_cast<size_t>(s_pairs[g]) * two_i;
        if (c0 + 1u < two_i) { dst[c0] = c.v[0] * osc; dst[c0 + 1u] = c.v[1] * osc_u; }
        if (c2 + 1u < two_i) { dst[c2] = c.v[4] * osc; dst[c2 + 1u] = c.v[5] * osc_u; }
    }
    if (ok1) {
        float* dst = gu + static_cast<size_t>(s_pairs[g + 8u]) * two_i;
        if (c0 + 1u < two_i) { dst[c0] = c.v[2] * osc; dst[c0 + 1u] = c.v[3] * osc_u; }
        if (c2 + 1u < two_i) { dst[c2] = c.v[6] * osc; dst[c2 + 1u] = c.v[7] * osc_u; }
    }
}

// Decodes weight rows k0..k0+15, columns n_strip..n_strip+127 into `s_tile` as f16 in [n][k]
// order (thread t: row t >> 4, columns (t & 15) * 8 .. +7). Out-of-range entries are 0.
__device__ __forceinline__ void tsuki_decode_tile_t(
    __half* s_tile, uint32_t tag, const uint8_t* __restrict__ w_base, const uint8_t* __restrict__ s_base,
    size_t wrow, size_t srow, uint32_t k0, uint32_t k_total, uint32_t n_strip, uint32_t n_total, uint32_t t
) {
    uint32_t kk = t >> 4, j = t & 15u;
    uint32_t k = k0 + kk, n = n_strip + j * 8u;
    __half* dst = s_tile + (j * 8u) * 16u + kk;
    if (k >= k_total || n + 7u >= n_total) {
        #pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) dst[e * 16u] = __float2half_rn(0.0f);
        return;
    }
    const uint8_t* w_row = w_base + static_cast<size_t>(k) * wrow;
    const uint8_t* s_row = s_base + static_cast<size_t>(k) * srow;
    if (tag == 0u) {
        uint32_t w32 = *reinterpret_cast<const uint32_t*>(w_row + (n >> 1));
        half2 hs = __float2half2_rn(decode_fp8_e4m3fn(s_row[n >> 4]));
        uint32_t p[4];
        e2m1x8_to_f16x2_scaled(w32, hs, p[0], p[1], p[2], p[3]);
        #pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            half2 h2 = *reinterpret_cast<const half2*>(&p[e]);
            dst[(2u * e) * 16u] = __low2half(h2);
            dst[(2u * e + 1u) * 16u] = __high2half(h2);
        }
    } else {
        uint32_t wa = *reinterpret_cast<const uint32_t*>(w_row + n);
        uint32_t wb = *reinterpret_cast<const uint32_t*>(w_row + n + 4u);
        float sc = fp8_block_scale(tag, s_row, n);
        float4 fa = decode_fp8x4(wa), fb = decode_fp8x4(wb);
        dst[0] = __float2half_rn(fa.x * sc); dst[16] = __float2half_rn(fa.y * sc);
        dst[32] = __float2half_rn(fa.z * sc); dst[48] = __float2half_rn(fa.w * sc);
        dst[64] = __float2half_rn(fb.x * sc); dst[80] = __float2half_rn(fb.y * sc);
        dst[96] = __float2half_rn(fb.z * sc); dst[112] = __float2half_rn(fb.w * sc);
    }
}

// Per-pair abs-max of the f32 rows that become the f16 A operand (gradients are tiny: they are
// scaled into [-1, 1] before the f16 conversion and scaled back in the epilogue).
__device__ __forceinline__ void tsuki_pair_absmax(
    float* s_amax, float* s_inv, float* s_red, const float* const* rows_ptr, uint32_t np, uint32_t len
) {
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    for (uint32_t pi = 0u; pi < np; ++pi) {
        const float* r = rows_ptr[pi];
        float m = 0.0f;
        for (uint32_t d = threadIdx.x; d < len; d += blockDim.x) m = fmaxf(m, fabsf(r[d]));
        m = wave32_max(m);
        if (lane == 0u) s_red[warp * ST_MOE_PAIRS + pi] = m;
    }
    __syncthreads();
    if (threadIdx.x < np) {
        float m = 0.0f;
        for (uint32_t w = 0u; w < (blockDim.x >> 5); ++w) m = fmaxf(m, s_red[w * ST_MOE_PAIRS + threadIdx.x]);
        s_amax[threadIdx.x] = m;
        s_inv[threadIdx.x] = (m > 0.0f) ? (1.0f / m) : 0.0f;
    }
    __syncthreads();
}

// 9b. v[p, r] = sum_c W2[c, r] * gy[row(p), c];  align[p] += sum_r act * v;  gu <- dL/d(W13q @ xn).
//     Grid: (n_work, ceil(inter / 128)), Block: 256.
extern "C" __global__ void smalltide_tsuki_moe_vjp_w2t(
    float* __restrict__ gu,              // [P, 2*inter] in: raw (gate, up); out: gradient wrt the W13 products
    float* __restrict__ align,           // [P, TSUKI_ALIGN_STRIDE] per-strip partial <E_k, gy> (column blockIdx.y)
    const float* __restrict__ gy,        // [rows, hidden] dL/d(moe_out)
    const uint8_t* __restrict__ pool,
    const uint32_t* __restrict__ work, const uint32_t* __restrict__ pairs, const uint32_t* __restrict__ route,
    uint64_t slab_stride, uint32_t hidden, uint32_t inter, float gate_cap, float up_cap
) {
    uint32_t wi = blockIdx.x;
    uint32_t slot = work[wi * 4u], p0 = work[wi * 4u + 1u], np = work[wi * 4u + 2u];
    if (np == 0u) return;
    uint32_t warp = threadIdx.x >> 5, l = threadIdx.x & 31u;
    uint32_t g = l >> 2, tid = l & 3u;
    __shared__ uint32_t s_pairs[ST_MOE_PAIRS];
    __shared__ float s_w[ST_MOE_PAIRS];
    __shared__ float s_amax[ST_MOE_PAIRS];
    __shared__ float s_inv[ST_MOE_PAIRS];
    __shared__ float s_red[8 * ST_MOE_PAIRS];
    __shared__ const float* s_rows[ST_MOE_PAIRS];
    __shared__ uint32_t s_tile32[128 * 8];
    __half* s_tile = reinterpret_cast<__half*>(s_tile32);
    if (threadIdx.x < np) {
        uint32_t pr = pairs[p0 + threadIdx.x];
        s_pairs[threadIdx.x] = pr;
        s_w[threadIdx.x] = __uint_as_float(route[(pr >> 3) * 16u + 8u + (pr & 7u)]);
        s_rows[threadIdx.x] = gy + static_cast<size_t>(pr >> 3) * hidden;
    }
    __syncthreads();
    tsuki_pair_absmax(s_amax, s_inv, s_red, s_rows, np, hidden);
    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    uint32_t tag = hdr->dtype_tag;
    size_t wrow = (tag == 0u) ? (inter >> 1) : inter;
    size_t srow = (tag == 0u) ? (inter >> 4) : (inter >> 5);
    const uint8_t* w_base = slab + hdr->w2_weight_offset;
    const uint8_t* s_base = slab + hdr->w2_scale_offset;
    uint32_t n_strip = blockIdx.y * 128u;
    bool ok0 = g < np, ok1 = (g + 8u) < np;
    const float* ar0 = ok0 ? s_rows[g] : gy;
    const float* ar1 = ok1 ? s_rows[g + 8u] : gy;
    float iv0 = ok0 ? s_inv[g] : 0.0f, iv1 = ok1 ? s_inv[g + 8u] : 0.0f;
    uint32_t nl = warp * 16u + g;
    const uint32_t* b_lo = s_tile32 + nl * 8u + tid * 2u;
    const uint32_t* b_hi = s_tile32 + (nl + 8u) * 8u + tid * 2u;
    MmaTile16x16 c = mma_zero();
    for (uint32_t k = 0u; k < hidden; k += 16u) {
        tsuki_decode_tile_t(s_tile, tag, w_base, s_base, wrow, srow, k, hidden, n_strip, inter, threadIdx.x);
        __syncthreads();
        uint32_t kb = k + tid * 4u;
        float4 xa = *reinterpret_cast<const float4*>(ar0 + kb);
        float4 xb = *reinterpret_cast<const float4*>(ar1 + kb);
        uint32_t a0 = pack_f16x2_rn(xa.x * iv0, xa.y * iv0), a2 = pack_f16x2_rn(xa.z * iv0, xa.w * iv0);
        uint32_t a1 = pack_f16x2_rn(xb.x * iv1, xb.y * iv1), a3 = pack_f16x2_rn(xb.z * iv1, xb.w * iv1);
        st_mma_16x16x16_f16(c, a0, a1, a2, a3, b_lo[0], b_lo[1], b_hi[0], b_hi[1]);
        __syncthreads();
    }
    float osc2 = (tag == 0u) ? hdr->w2_outer_scale : 1.0f;
    float osc = (tag == 0u) ? hdr->w13_outer_scale : 1.0f;
    float osc_u = (tag == 0u) ? slab_w3_outer(hdr) : 1.0f;
    float gc = slab_plain_swiglu(hdr) ? 0.0f : gate_cap;
    float uc = slab_plain_swiglu(hdr) ? 0.0f : up_cap;
    uint32_t r_a = n_strip + warp * 16u + tid * 2u, r_b = r_a + 8u;
    float al0 = 0.0f, al1 = 0.0f;
    #pragma unroll
    for (uint32_t q = 0u; q < 8u; ++q) {
        // q: 0,1 -> pair g cols r_a,r_a+1; 2,3 -> pair g+8 cols r_a,r_a+1; 4,5 -> pair g cols r_b,+1; 6,7 -> pair g+8.
        bool hi_pair = (q & 2u) != 0u;
        if (hi_pair ? !ok1 : !ok0) continue;
        uint32_t pi = hi_pair ? (g + 8u) : g;
        uint32_t r = ((q & 4u) ? r_b : r_a) + (q & 1u);
        if (r >= inter) continue;
        float* p = gu + static_cast<size_t>(s_pairs[pi]) * (2u * inter) + 2u * r;
        float gr = p[0], ur = p[1];
        float v = c.v[q] * s_amax[pi] * osc2;
        float sg = sigmoid_f32(gr);
        float G, dG, U, dU;
        if (gc > 0.0f) {
            float tg = tanhf(gr / gc);
            G = gc * tg * sg;
            dG = (1.0f - tg * tg) * sg + gc * tg * sg * (1.0f - sg);
        } else {
            G = gr * sg;
            dG = sg + gr * sg * (1.0f - sg);
        }
        if (uc > 0.0f) {
            float tu = tanhf(ur / uc);
            U = uc * tu;
            dU = 1.0f - tu * tu;
        } else {
            U = ur;
            dU = 1.0f;
        }
        float av = G * U * v;
        if (hi_pair) al1 += av; else al0 += av;
        float wv = s_w[pi] * v;
        p[0] = wv * dG * U * osc;
        p[1] = wv * G * dU * osc_u;
    }
    // Per-pair alignment partial of this strip: sum the 4 lanes of a group, then the 8 warps.
    al0 += __shfl_xor_sync(0xFFFFFFFFu, al0, 1); al0 += __shfl_xor_sync(0xFFFFFFFFu, al0, 2);
    al1 += __shfl_xor_sync(0xFFFFFFFFu, al1, 1); al1 += __shfl_xor_sync(0xFFFFFFFFu, al1, 2);
    if (tid == 0u) {
        s_red[warp * ST_MOE_PAIRS + g] = al0;
        s_red[warp * ST_MOE_PAIRS + g + 8u] = al1;
    }
    __syncthreads();
    if (threadIdx.x < np && blockIdx.y < TSUKI_ALIGN_STRIDE) {
        float a = 0.0f;
        for (uint32_t w = 0u; w < (blockDim.x >> 5); ++w) a += s_red[w * ST_MOE_PAIRS + threadIdx.x];
        align[static_cast<size_t>(s_pairs[threadIdx.x]) * TSUKI_ALIGN_STRIDE + blockIdx.y] = a;
    }
}

// 9c. gx_pair[p, h] = sum_j W13[j, h] * gu[p, j].  Grid: (n_work, ceil(hidden / 128)), Block: 256.
extern "C" __global__ void smalltide_tsuki_moe_vjp_w13t(
    float* __restrict__ gx_pair,         // [P, hidden]
    const float* __restrict__ gu,        // [P, 2*inter]
    const uint8_t* __restrict__ pool,
    const uint32_t* __restrict__ work, const uint32_t* __restrict__ pairs,
    uint64_t slab_stride, uint32_t hidden, uint32_t inter
) {
    uint32_t wi = blockIdx.x;
    uint32_t slot = work[wi * 4u], p0 = work[wi * 4u + 1u], np = work[wi * 4u + 2u];
    if (np == 0u) return;
    uint32_t warp = threadIdx.x >> 5, l = threadIdx.x & 31u;
    uint32_t g = l >> 2, tid = l & 3u;
    uint32_t two_i = 2u * inter;
    __shared__ uint32_t s_pairs[ST_MOE_PAIRS];
    __shared__ float s_amax[ST_MOE_PAIRS];
    __shared__ float s_inv[ST_MOE_PAIRS];
    __shared__ float s_red[8 * ST_MOE_PAIRS];
    __shared__ const float* s_rows[ST_MOE_PAIRS];
    __shared__ uint32_t s_tile32[128 * 8];
    __half* s_tile = reinterpret_cast<__half*>(s_tile32);
    if (threadIdx.x < np) {
        uint32_t pr = pairs[p0 + threadIdx.x];
        s_pairs[threadIdx.x] = pr;
        s_rows[threadIdx.x] = gu + static_cast<size_t>(pr) * two_i;
    }
    __syncthreads();
    tsuki_pair_absmax(s_amax, s_inv, s_red, s_rows, np, two_i);
    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    uint32_t tag = hdr->dtype_tag;
    size_t wrow = (tag == 0u) ? (hidden >> 1) : hidden;
    size_t srow = (tag == 0u) ? (hidden >> 4) : (hidden >> 5);
    const uint8_t* w_base = slab + hdr->w13_weight_offset;
    const uint8_t* s_base = slab + hdr->w13_scale_offset;
    uint32_t n_strip = blockIdx.y * 128u;
    bool ok0 = g < np, ok1 = (g + 8u) < np;
    const float* ar0 = ok0 ? s_rows[g] : gu;
    const float* ar1 = ok1 ? s_rows[g + 8u] : gu;
    float iv0 = ok0 ? s_inv[g] : 0.0f, iv1 = ok1 ? s_inv[g + 8u] : 0.0f;
    uint32_t nl = warp * 16u + g;
    const uint32_t* b_lo = s_tile32 + nl * 8u + tid * 2u;
    const uint32_t* b_hi = s_tile32 + (nl + 8u) * 8u + tid * 2u;
    MmaTile16x16 c = mma_zero();
    for (uint32_t k = 0u; k < two_i; k += 16u) {
        tsuki_decode_tile_t(s_tile, tag, w_base, s_base, wrow, srow, k, two_i, n_strip, hidden, threadIdx.x);
        __syncthreads();
        uint32_t kb = k + tid * 4u;
        float4 xa = *reinterpret_cast<const float4*>(ar0 + kb);
        float4 xb = *reinterpret_cast<const float4*>(ar1 + kb);
        uint32_t a0 = pack_f16x2_rn(xa.x * iv0, xa.y * iv0), a2 = pack_f16x2_rn(xa.z * iv0, xa.w * iv0);
        uint32_t a1 = pack_f16x2_rn(xb.x * iv1, xb.y * iv1), a3 = pack_f16x2_rn(xb.z * iv1, xb.w * iv1);
        st_mma_16x16x16_f16(c, a0, a1, a2, a3, b_lo[0], b_lo[1], b_hi[0], b_hi[1]);
        __syncthreads();
    }
    uint32_t c0 = n_strip + warp * 16u + tid * 2u, c2 = c0 + 8u;
    if (ok0) {
        float mul = s_amax[g];
        float* dst = gx_pair + static_cast<size_t>(s_pairs[g]) * hidden;
        if (c0 + 1u < hidden) { dst[c0] = c.v[0] * mul; dst[c0 + 1u] = c.v[1] * mul; }
        if (c2 + 1u < hidden) { dst[c2] = c.v[4] * mul; dst[c2 + 1u] = c.v[5] * mul; }
    }
    if (ok1) {
        float mul = s_amax[g + 8u];
        float* dst = gx_pair + static_cast<size_t>(s_pairs[g + 8u]) * hidden;
        if (c0 + 1u < hidden) { dst[c0] = c.v[2] * mul; dst[c0 + 1u] = c.v[3] * mul; }
        if (c2 + 1u < hidden) { dst[c2] = c.v[6] * mul; dst[c2 + 1u] = c.v[7] * mul; }
    }
}

// 9d. out[r, :] = sum_k gx_pair[r*8+k, :] + sum_k c_k * router_w[e_k, :],
//     c_k = w_k * (a_k - abar) * (1 - s_k)  (d moe_out / d logit_k with the selection held fixed).
//     Optionally writes the router target `dy_rt[r, e_k] = (w_k / sum w) * (a_k - abar) * sw`
//     (the same expression as `smalltide_tsuki_moe_router_dy_f32`, with the relayed gradient).
//     Grid: (rows, 1, 1), Block: 256.
extern "C" __global__ void smalltide_tsuki_moe_vjp_finish(
    float* __restrict__ out,             // [rows, hidden] (may be nullptr)
    float* __restrict__ dy_rt,           // [rows, n_exp] (may be nullptr; zeroed by the kernel)
    const float* __restrict__ gx_pair,   // [rows*8, hidden]
    const float* __restrict__ align,     // [rows*8, TSUKI_ALIGN_STRIDE]
    const uint32_t* __restrict__ route,  // [rows, 16]
    const float* __restrict__ logits,    // [rows, n_exp]
    const float* __restrict__ router_w,  // [n_exp, hidden]
    const float* __restrict__ row_sw,    // [rows] (may be nullptr)
    uint32_t rows, uint32_t hidden, uint32_t n_exp, uint32_t n_strips
) {
    uint32_t r = blockIdx.x;
    if (r >= rows) return;
    uint32_t tid = threadIdx.x;
    __shared__ uint32_t s_e[8];
    __shared__ float s_wk[8];
    __shared__ float s_sk[8];
    __shared__ float s_ak[8];
    __shared__ float s_ck[8];
    const uint32_t* rt = route + static_cast<size_t>(r) * 16u;
    if (dy_rt != nullptr) {
        float* o = dy_rt + static_cast<size_t>(r) * n_exp;
        for (uint32_t e = tid; e < n_exp; e += blockDim.x) o[e] = 0.0f;
    }
    if (tid < 8u) {
        uint32_t e = rt[tid];
        if (e >= n_exp) e = n_exp - 1u;
        s_e[tid] = e;
        s_wk[tid] = __uint_as_float(rt[8u + tid]);
        s_sk[tid] = 1.0f / (1.0f + expf(-logits[static_cast<size_t>(r) * n_exp + e]));
        const float* al = align + (static_cast<size_t>(r) * 8u + tid) * TSUKI_ALIGN_STRIDE;
        float a = 0.0f;
        for (uint32_t j = 0u; j < n_strips && j < TSUKI_ALIGN_STRIDE; ++j) a += al[j];
        s_ak[tid] = a;
    }
    __syncthreads();
    if (tid == 0u) {
        float wsum = 0.0f, abar = 0.0f;
        for (uint32_t k = 0u; k < 8u; ++k) { wsum += s_wk[k]; abar += s_wk[k] * s_ak[k]; }
        float inv_ws = 1.0f / fmaxf(wsum, 1e-8f);
        abar *= inv_ws;
        float sw = (row_sw != nullptr) ? row_sw[r] : 1.0f;
        for (uint32_t k = 0u; k < 8u; ++k) {
            s_ck[k] = s_wk[k] * (s_ak[k] - abar) * (1.0f - s_sk[k]);
            if (dy_rt != nullptr) {
                dy_rt[static_cast<size_t>(r) * n_exp + s_e[k]] += (s_wk[k] * inv_ws) * (s_ak[k] - abar) * sw;
            }
        }
    }
    __syncthreads();
    if (out == nullptr) return;
    const float* gp = gx_pair + static_cast<size_t>(r) * 8u * hidden;
    float* o = out + static_cast<size_t>(r) * hidden;
    for (uint32_t d = tid; d < hidden; d += blockDim.x) {
        float acc = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            acc += gp[static_cast<size_t>(k) * hidden + d];
            acc = fmaf(s_ck[k], router_w[static_cast<size_t>(s_e[k]) * hidden + d], acc);
        }
        o[d] = acc;
    }
}

// Block-wide sum helper for the row kernels below (256 threads, `s_red` holds 8 floats).
__device__ __forceinline__ float tsuki_block_sum(float v, float* s_red) {
    uint32_t lane = threadIdx.x & 31u, wid = threadIdx.x >> 5;
    v = wave32_sum(v);
    if (lane == 0u) s_red[wid] = v;
    __syncthreads();
    float t = 0.0f;
    for (uint32_t w = 0u; w < (blockDim.x >> 5); ++w) t += s_red[w];
    __syncthreads();
    return t;
}

// 9e. RMSNorm transpose: y = x * ir * w, ir = rsqrt(mean(x^2) + eps)
//     out = ir * (g * w - xh * mean(g * w * xh)),  xh = x * ir.   Grid: (rows), Block: 256.
extern "C" __global__ void smalltide_tsuki_rmsnorm_vjp_f32(
    float* __restrict__ out, const float* __restrict__ g, const float* __restrict__ x,
    const float* __restrict__ w, uint32_t rows, uint32_t hidden, float eps
) {
    uint32_t r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float s_red[8];
    const float* xr = x + static_cast<size_t>(r) * hidden;
    const float* gr = g + static_cast<size_t>(r) * hidden;
    float sq = 0.0f, gx = 0.0f;
    for (uint32_t d = threadIdx.x; d < hidden; d += blockDim.x) {
        float v = xr[d];
        sq = fmaf(v, v, sq);
        gx = fmaf(gr[d] * w[d], v, gx);
    }
    float tq = tsuki_block_sum(sq, s_red);
    float tg = tsuki_block_sum(gx, s_red);
    float inv_h = 1.0f / static_cast<float>(hidden);
    float ir = rsqrtf(tq * inv_h + eps);
    float coef = tg * ir * ir * inv_h; // mean(g w xh) * ir, applied to x
    float* o = out + static_cast<size_t>(r) * hidden;
    for (uint32_t d = threadIdx.x; d < hidden; d += blockDim.x) {
        o[d] = ir * (gr[d] * w[d] - xr[d] * coef);
    }
}

// 9f. Residual mix over explicitly addressed states (the last state is the layer's `cur`):
//     ir_s = rsqrt(mean(st_s^2) + eps), score_s = <st_s, q> * ir_s / sqrt(H), alpha = softmax(score),
//     out = sum_s alpha_s * ir_s * st_s        (identical to `smalltide_attn_res_mix_rows_f32`).
//     Grid: (rows), Block: 256.
extern "C" __global__ void smalltide_tsuki_mix_ptrs_fwd_f32(
    float* __restrict__ out,
    const float* st0, const float* st1, const float* st2, const float* st3, const float* st4,
    const float* __restrict__ query, uint32_t n_states, uint32_t rows, uint32_t hidden, float eps
) {
    uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const float* st[5] = { st0, st1, st2, st3, st4 };
    __shared__ float s_red[8];
    float inv_sqrt_h = rsqrtf(static_cast<float>(hidden));
    float sc[5], ir[5];
    for (uint32_t s = 0u; s < n_states; ++s) {
        const float* p = st[s] + static_cast<size_t>(r) * hidden;
        float sq = 0.0f, dot = 0.0f;
        for (uint32_t d = threadIdx.x; d < hidden; d += blockDim.x) {
            float v = p[d];
            sq = fmaf(v, v, sq);
            dot = fmaf(v, query[d], dot);
        }
        float tq = tsuki_block_sum(sq, s_red);
        float td = tsuki_block_sum(dot, s_red);
        ir[s] = rsqrtf(tq / static_cast<float>(hidden) + eps);
        sc[s] = td * ir[s] * inv_sqrt_h;
    }
    float m = sc[0];
    for (uint32_t s = 1u; s < n_states; ++s) m = fmaxf(m, sc[s]);
    float sum = 0.0f;
    for (uint32_t s = 0u; s < n_states; ++s) { sc[s] = expf(sc[s] - m); sum += sc[s]; }
    float inv = 1.0f / fmaxf(sum, 1e-12f);
    float* o = out + static_cast<size_t>(r) * hidden;
    for (uint32_t d = threadIdx.x; d < hidden; d += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t s = 0u; s < n_states; ++s) {
            acc = fmaf(sc[s] * inv * ir[s], st[s][static_cast<size_t>(r) * hidden + d], acc);
        }
        o[d] = acc;
    }
}

// 9g. Transpose of 9f (value path + softmax-score path + per-state RMS normalization):
//     go_s += ir_s * (alpha_s * g + dsc_s * q / sqrt(H) - (alpha_s * v_s + dsc_s * score_s) / H * n_s)
//     with n_s = st_s * ir_s, v_s = <n_s, g>, dsc_s = alpha_s * (v_s - sum_j alpha_j v_j).
//     `go_s == nullptr` skips a state. Grid: (rows), Block: 256.
extern "C" __global__ void smalltide_tsuki_mix_ptrs_vjp_f32(
    const float* __restrict__ g,
    const float* st0, const float* st1, const float* st2, const float* st3, const float* st4,
    float* go0, float* go1, float* go2, float* go3, float* go4,
    const float* __restrict__ query, uint32_t n_states, uint32_t rows, uint32_t hidden, float eps
) {
    uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const float* st[5] = { st0, st1, st2, st3, st4 };
    float* go[5] = { go0, go1, go2, go3, go4 };
    __shared__ float s_red[8];
    float inv_sqrt_h = rsqrtf(static_cast<float>(hidden));
    float inv_h = 1.0f / static_cast<float>(hidden);
    const float* gr = g + static_cast<size_t>(r) * hidden;
    float sc[5], ir[5], vs[5], al[5];
    for (uint32_t s = 0u; s < n_states; ++s) {
        const float* p = st[s] + static_cast<size_t>(r) * hidden;
        float sq = 0.0f, dot = 0.0f, dg = 0.0f;
        for (uint32_t d = threadIdx.x; d < hidden; d += blockDim.x) {
            float v = p[d];
            sq = fmaf(v, v, sq);
            dot = fmaf(v, query[d], dot);
            dg = fmaf(v, gr[d], dg);
        }
        float tq = tsuki_block_sum(sq, s_red);
        float td = tsuki_block_sum(dot, s_red);
        float tg = tsuki_block_sum(dg, s_red);
        ir[s] = rsqrtf(tq * inv_h + eps);
        sc[s] = td * ir[s] * inv_sqrt_h;
        vs[s] = tg * ir[s];
    }
    float m = sc[0];
    for (uint32_t s = 1u; s < n_states; ++s) m = fmaxf(m, sc[s]);
    float sum = 0.0f;
    for (uint32_t s = 0u; s < n_states; ++s) { al[s] = expf(sc[s] - m); sum += al[s]; }
    float inv = 1.0f / fmaxf(sum, 1e-12f);
    float vbar = 0.0f;
    for (uint32_t s = 0u; s < n_states; ++s) { al[s] *= inv; vbar += al[s] * vs[s]; }
    float ca[5], cq[5], cs[5];
    for (uint32_t s = 0u; s < n_states; ++s) {
        float dsc = al[s] * (vs[s] - vbar);
        ca[s] = ir[s] * al[s];
        cq[s] = ir[s] * dsc * inv_sqrt_h;
        cs[s] = -ir[s] * ir[s] * (al[s] * vs[s] + dsc * sc[s]) * inv_h;
    }
    for (uint32_t d = threadIdx.x; d < hidden; d += blockDim.x) {
        float gv = gr[d], qv = query[d];
        for (uint32_t s = 0u; s < n_states; ++s) {
            if (go[s] == nullptr) continue;
            size_t idx = static_cast<size_t>(r) * hidden + d;
            go[s][idx] += ca[s] * gv + cq[s] * qv + cs[s] * st[s][idx];
        }
    }
}

// 9h. y[i] += a * x[i]
extern "C" __global__ void smalltide_tsuki_axpy_f32(
    float* __restrict__ y, const float* __restrict__ x, float a, uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = fmaf(a, x[i], y[i]);
}

// ---------------------------------------------------------------------------
// Tsuki `--attn-query-targets` (Inkling-2-Mini): VJP of "scale -> per-head L2 clip -> tau -> softmax
// attention" w.r.t. the raw `wq` output, with the K / V cache, the relative bias and the sinks fixed.
//    u  [rows, n_q_heads, 128] = cotangent of the attention output before the output gate
//    dq [rows, n_q_heads, 128] = cotangent of the raw query
// One block = one (query head, row); 4 warps share the keys, lane = 4 of the 128 dims.
// ---------------------------------------------------------------------------
extern "C" __global__ void smalltide_inkling2_query_vjp_f32(
    float* __restrict__ dq, const float* __restrict__ u, const float* __restrict__ q_raw,
    const float* __restrict__ q_scale, const uint8_t* __restrict__ k_cache, const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_cache, const float* __restrict__ v_scales, const float* __restrict__ rel_table,
    const float* __restrict__ sinks, const uint32_t* __restrict__ page_table, uint32_t n_q_heads,
    uint32_t n_kv_heads, uint32_t max_seq, uint32_t window, uint32_t pos0, uint32_t rel_extent,
    float inv_sqrt_d, uint32_t v_q4, float threshold, float tau_alpha, float tau_floor
) {
    uint32_t qh = blockIdx.x, t = blockIdx.y;
    if (qh >= n_q_heads) return;
    uint32_t kvh = qh / (n_q_heads / n_kv_heads);
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    uint32_t p = pos0 + t;
    uint32_t k_start = (window != 0u && p + 1u > window) ? (p + 1u - window) : 0u;
    const size_t row = (static_cast<size_t>(t) * n_q_heads + qh) * 128u;

    // Same clip + tau as `smalltide_head_l2_clip_rows_f32`.
    float4 sc4 = reinterpret_cast<const float4*>(q_scale + static_cast<size_t>(qh) * 128u)[lane];
    float4 v4 = reinterpret_cast<const float4*>(q_raw + row)[lane];
    v4.x *= sc4.x; v4.y *= sc4.y; v4.z *= sc4.z; v4.w *= sc4.w;
    float nrm = sqrtf(wave32_sum(v4.x * v4.x + v4.y * v4.y + v4.z * v4.z + v4.w * v4.w));
    float clip = threshold / (nrm + 1e-6f);
    bool clipped = clip < 1.0f;
    float f = clipped ? clip : 1.0f;
    if (tau_alpha != 0.0f) f *= 1.0f + tau_alpha * logf(fmaxf((static_cast<float>(p) + 1.0f) / tau_floor, 1.0f));
    float4 u4 = reinterpret_cast<const float4*>(u + row)[lane];

    const float LOG2E = 1.4426950408889634f;
    const uint8_t* kb = k_cache + static_cast<size_t>(kvh) * 128u;
    const uint8_t* vb = v_cache + static_cast<size_t>(kvh) * 128u;
    const size_t kv_stride = static_cast<size_t>(n_kv_heads) * 128u;
    const float* rel = (rel_table != nullptr) ? rel_table + (static_cast<size_t>(t) * n_q_heads + qh) * rel_extent : nullptr;
    float m = -1e30f, l = 0.0f, sa = 0.0f;
    float4 spk = make_float4(0, 0, 0, 0), spa = make_float4(0, 0, 0, 0);
    for (uint32_t kp = k_start + warp; kp <= p; kp += 4u) {
        uint32_t slot = kv_phys(page_table, (window != 0u) ? (kp % max_seq) : kp);
        uint32_t dist = p - kp;
        size_t si = static_cast<size_t>(slot) * n_kv_heads + kvh;
        float4 k4 = decode_fp8x4(reinterpret_cast<const uint32_t*>(kb + static_cast<size_t>(slot) * kv_stride)[lane]);
        float ks = k_scales[si] * inv_sqrt_d;
        k4.x *= ks; k4.y *= ks; k4.z *= ks; k4.w *= ks;
        float4 vv;
        if (v_q4 != 0u) {
            vv = kv_load_v_q4(v_cache, v_scales, si, lane);
        } else {
            vv = decode_fp8x4(reinterpret_cast<const uint32_t*>(vb + static_cast<size_t>(slot) * kv_stride)[lane]);
            float vs = v_scales[si];
            vv.x *= vs; vv.y *= vs; vv.z *= vs; vv.w *= vs;
        }
        float dots = wave32_sum(k4.x * v4.x + k4.y * v4.y + k4.z * v4.z + k4.w * v4.w) * f;
        float a = wave32_sum(u4.x * vv.x + u4.y * vv.y + u4.z * vv.z + u4.w * vv.w);
        float sc = (dots + ((rel != nullptr && dist < rel_extent) ? rel[dist] : 0.0f)) * LOG2E;
        float mn = fmaxf(m, sc);
        float al = exp2f(m - mn), pr = exp2f(sc - mn), pa = pr * a;
        l = l * al + pr; sa = sa * al + pa; m = mn;
        spk.x = fmaf(k4.x, pr, spk.x * al); spk.y = fmaf(k4.y, pr, spk.y * al);
        spk.z = fmaf(k4.z, pr, spk.z * al); spk.w = fmaf(k4.w, pr, spk.w * al);
        spa.x = fmaf(k4.x, pa, spa.x * al); spa.y = fmaf(k4.y, pa, spa.y * al);
        spa.z = fmaf(k4.z, pa, spa.z * al); spa.w = fmaf(k4.w, pa, spa.w * al);
    }
    __shared__ float s_m[4], s_l[4], s_a[4];
    __shared__ float4 s_k[4][32], s_p[4][32];
    if (lane == 0u) { s_m[warp] = m; s_l[warp] = l; s_a[warp] = sa; }
    s_k[warp][lane] = spk;
    s_p[warp][lane] = spa;
    __syncthreads();
    if (warp != 0u) return;
    // The sink is one more softmax entry with K = 0 and V = 0: it only adds to the denominator.
    float sink = (sinks != nullptr) ? sinks[static_cast<size_t>(t) * n_q_heads + qh] * LOG2E : -1e30f;
    float mb = sink;
    for (uint32_t w = 0u; w < 4u; ++w) if (s_l[w] > 0.0f) mb = fmaxf(mb, s_m[w]);
    float lb = (sinks != nullptr) ? exp2f(sink - mb) : 0.0f, ab = 0.0f;
    float4 kk = make_float4(0, 0, 0, 0), pk = make_float4(0, 0, 0, 0);
    for (uint32_t w = 0u; w < 4u; ++w) {
        if (!(s_l[w] > 0.0f)) continue;
        float e = exp2f(s_m[w] - mb);
        lb += s_l[w] * e; ab += s_a[w] * e;
        float4 a4 = s_k[w][lane], b4 = s_p[w][lane];
        kk.x = fmaf(a4.x, e, kk.x); kk.y = fmaf(a4.y, e, kk.y); kk.z = fmaf(a4.z, e, kk.z); kk.w = fmaf(a4.w, e, kk.w);
        pk.x = fmaf(b4.x, e, pk.x); pk.y = fmaf(b4.y, e, pk.y); pk.z = fmaf(b4.z, e, pk.z); pk.w = fmaf(b4.w, e, pk.w);
    }
    float inv = (lb > 1e-30f) ? 1.0f / lb : 0.0f;
    float am = ab * inv;
    float4 g = make_float4((pk.x - am * kk.x) * inv, (pk.y - am * kk.y) * inv, (pk.z - am * kk.z) * inv, (pk.w - am * kk.w) * inv);
    // d(clip)/dv = f (I - v v^T / (n (n + eps))) while the clip is active, f I otherwise.
    float back = 0.0f;
    if (clipped) back = wave32_sum(g.x * v4.x + g.y * v4.y + g.z * v4.z + g.w * v4.w) / (nrm * (nrm + 1e-6f));
    float4 out;
    out.x = f * (g.x - back * v4.x) * sc4.x; out.y = f * (g.y - back * v4.y) * sc4.y;
    out.z = f * (g.z - back * v4.z) * sc4.z; out.w = f * (g.w - back * v4.w) * sc4.w;
    reinterpret_cast<float4*>(dq + row)[lane] = out;
}
