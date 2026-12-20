// SmallTide RDNA 4 (gfx1201 / RX 9070 XT 16 GB) Qwen4-35B-A3B HIP Kernels.
// 1:1 Wave32 port of `crates/smalltide-backend-cuda/kernels/qwen4_ops.cuh`.

#pragma once

// =================================================================================================
// 1. Grouped Zero-Centered RMSNorm (`Qwen4MoeTextRMSNorm`: `norm(x) * (1.0 + weight)`)
// =================================================================================================

extern "C" __global__ void smalltide_qwen4_rmsnorm_1plus_f32(
    float* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ weight,
    uint32_t rows,
    uint32_t groups,
    uint32_t group_size,
    uint32_t weight_per_group,
    float eps
) {
    uint32_t g = blockIdx.x;
    uint32_t r = blockIdx.y;
    if (r >= rows || g >= groups) return;

    size_t base = (static_cast<size_t>(r) * groups + g) * group_size;
    const float* xr = x + base;
    float* orow = out + base;
    const float* wr = weight + (weight_per_group ? static_cast<size_t>(g) * group_size : 0u);

    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    uint32_t n_warps = blockDim.x >> 5;

    float sq = 0.0f;
    if ((group_size & 3u) == 0u) {
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        uint32_t n4 = group_size >> 2;
        for (uint32_t i = tid; i < n4; i += blockDim.x) {
            float4 v = x4[i];
            sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
        }
    } else {
        for (uint32_t i = tid; i < group_size; i += blockDim.x) {
            float v = xr[i];
            sq = fmaf(v, v, sq);
        }
    }

    __shared__ float s_warp[32];
    __shared__ float s_inv;
    sq = wave32_sum(sq);
    if (lane == 0u) s_warp[wid] = sq;
    __syncthreads();
    if (wid == 0u) {
        float v = (lane < n_warps) ? s_warp[lane] : 0.0f;
        float tot = wave32_sum(v);
        if (lane == 0u) s_inv = rsqrtf(tot / static_cast<float>(group_size) + eps);
    }
    __syncthreads();
    float inv = s_inv;

    if ((group_size & 3u) == 0u) {
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const float4* w4 = reinterpret_cast<const float4*>(wr);
        float4* o4 = reinterpret_cast<float4*>(orow);
        uint32_t n4 = group_size >> 2;
        for (uint32_t i = tid; i < n4; i += blockDim.x) {
            float4 v = x4[i];
            float4 w = w4[i];
            o4[i] = make_float4(
                v.x * inv * (1.0f + w.x),
                v.y * inv * (1.0f + w.y),
                v.z * inv * (1.0f + w.z),
                v.w * inv * (1.0f + w.w)
            );
        }
    } else {
        for (uint32_t i = tid; i < group_size; i += blockDim.x) {
            orow[i] = xr[i] * inv * (1.0f + wr[i]);
        }
    }
}

// =================================================================================================
// 2. 4-Stream Hyper-Connections (`Qwen4MoeTextGatedResidual`)
// =================================================================================================

extern "C" __global__ void smalltide_qwen4_repeat_hc_f32(
    float* __restrict__ out,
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
    float4* dst = reinterpret_cast<float4*>(out + static_cast<size_t>(r) * hc_count * hidden);
    for (uint32_t s = 0u; s < hc_count; ++s) {
        dst[static_cast<size_t>(s) * h4 + d4] = v;
    }
}

extern "C" __global__ void smalltide_qwen4_scale_silu_f32(
    float* __restrict__ x,
    float scale,
    uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i] * scale;
    x[i] = v / (1.0f + expf(-v));
}

extern "C" __global__ void smalltide_qwen4_hc_mix_reduce_f32(
    float* __restrict__ out,
    const float* __restrict__ w_up,
    const float* __restrict__ h_norm,
    uint32_t rows,
    uint32_t hc_count,
    uint32_t hidden
) {
    uint32_t d4 = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t r = blockIdx.y;
    uint32_t h4 = hidden >> 2;
    if (r >= rows || d4 >= h4) return;

    const float4* wu = reinterpret_cast<const float4*>(w_up + static_cast<size_t>(r) * hc_count * hidden);
    const float4* hn = reinterpret_cast<const float4*>(h_norm + static_cast<size_t>(r) * hc_count * hidden);
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t s = 0u; s < hc_count; ++s) {
        size_t off = static_cast<size_t>(s) * h4 + d4;
        float4 u = wu[off];
        float4 h = hn[off];
        acc.x = fmaf(sigmoid_f32(u.x), h.x, acc.x);
        acc.y = fmaf(sigmoid_f32(u.y), h.y, acc.y);
        acc.z = fmaf(sigmoid_f32(u.z), h.z, acc.z);
        acc.w = fmaf(sigmoid_f32(u.w), h.w, acc.w);
    }
    float inv_c = 1.0f / static_cast<float>(hc_count);
    reinterpret_cast<float4*>(out + static_cast<size_t>(r) * hidden)[d4] =
        make_float4(acc.x * inv_c, acc.y * inv_c, acc.z * inv_c, acc.w * inv_c);
}

extern "C" __global__ void smalltide_qwen4_hc_inject_f32(
    float* __restrict__ hyper,
    const float* __restrict__ y,
    const float* __restrict__ inj_raw,
    float* __restrict__ h_norm_out,
    const float* __restrict__ norm_w,
    const float* __restrict__ shared_out,
    const float* __restrict__ shared_gate,
    uint32_t rows,
    uint32_t hc_count,
    uint32_t hidden,
    float eps
) {
    uint32_t s = blockIdx.x;
    uint32_t r = blockIdx.y;
    if (r >= rows || s >= hc_count) return;

    uint32_t tid = threadIdx.x;
    uint32_t h4 = hidden >> 2;
    float inv_c = 1.0f / static_cast<float>(hc_count);
    float w = 2.0f * sigmoid_f32(inj_raw[static_cast<size_t>(r) * 16u + s] * inv_c);
    bool has_sh = (shared_out != nullptr);
    float sh_g = has_sh ? sigmoid_f32(shared_gate[static_cast<size_t>(r) * 16u]) : 0.0f;

    const float4* yp = reinterpret_cast<const float4*>(y + static_cast<size_t>(r) * hidden);
    const float4* sp = has_sh ? reinterpret_cast<const float4*>(shared_out + static_cast<size_t>(r) * hidden) : nullptr;
    float4* hp = reinterpret_cast<float4*>(hyper + (static_cast<size_t>(r) * hc_count + s) * hidden);

    if (h_norm_out == nullptr) {
        for (uint32_t i = tid; i < h4; i += 256u) {
            float4 yv = yp[i];
            if (has_sh) {
                float4 sv = sp[i];
                yv.x = fmaf(sh_g, sv.x, yv.x);
                yv.y = fmaf(sh_g, sv.y, yv.y);
                yv.z = fmaf(sh_g, sv.z, yv.z);
                yv.w = fmaf(sh_g, sv.w, yv.w);
            }
            float4 hv = hp[i];
            hp[i] = make_float4(
                fmaf(w, yv.x, hv.x),
                fmaf(w, yv.y, hv.y),
                fmaf(w, yv.z, hv.z),
                fmaf(w, yv.w, hv.w)
            );
        }
        return;
    }

    float sq = 0.0f;
    float4 r0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 r1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (h4 == 512u) {
        float4 y0 = yp[tid], h0 = hp[tid];
        float4 y1 = yp[tid + 256u], h1 = hp[tid + 256u];
        if (has_sh) {
            float4 s0 = sp[tid], s1 = sp[tid + 256u];
            y0.x = fmaf(sh_g, s0.x, y0.x); y0.y = fmaf(sh_g, s0.y, y0.y);
            y0.z = fmaf(sh_g, s0.z, y0.z); y0.w = fmaf(sh_g, s0.w, y0.w);
            y1.x = fmaf(sh_g, s1.x, y1.x); y1.y = fmaf(sh_g, s1.y, y1.y);
            y1.z = fmaf(sh_g, s1.z, y1.z); y1.w = fmaf(sh_g, s1.w, y1.w);
        }
        r0 = make_float4(fmaf(w, y0.x, h0.x), fmaf(w, y0.y, h0.y), fmaf(w, y0.z, h0.z), fmaf(w, y0.w, h0.w));
        hp[tid] = r0;
        r1 = make_float4(fmaf(w, y1.x, h1.x), fmaf(w, y1.y, h1.y), fmaf(w, y1.z, h1.z), fmaf(w, y1.w, h1.w));
        hp[tid + 256u] = r1;
        sq = fmaf(r0.x, r0.x, fmaf(r0.y, r0.y, fmaf(r0.z, r0.z, r0.w * r0.w)));
        sq = fmaf(r1.x, r1.x, fmaf(r1.y, r1.y, fmaf(r1.z, r1.z, fmaf(r1.w, r1.w, sq))));
    } else {
        for (uint32_t i = tid; i < h4; i += 256u) {
            float4 yv = yp[i], hv = hp[i];
            if (has_sh) {
                float4 sv = sp[i];
                yv.x = fmaf(sh_g, sv.x, yv.x);
                yv.y = fmaf(sh_g, sv.y, yv.y);
                yv.z = fmaf(sh_g, sv.z, yv.z);
                yv.w = fmaf(sh_g, sv.w, yv.w);
            }
            float4 nv = make_float4(fmaf(w, yv.x, hv.x), fmaf(w, yv.y, hv.y), fmaf(w, yv.z, hv.z), fmaf(w, yv.w, hv.w));
            hp[i] = nv;
            sq = fmaf(nv.x, nv.x, fmaf(nv.y, nv.y, fmaf(nv.z, nv.z, fmaf(nv.w, nv.w, sq))));
        }
    }

    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    __shared__ float s_warp[8];
    __shared__ float s_inv;
    sq = wave32_sum(sq);
    if (lane == 0u) s_warp[wid] = sq;
    __syncthreads();
    if (wid == 0u) {
        float v = (lane < 8u) ? s_warp[lane] : 0.0f;
        float tot = wave32_sum(v);
        if (lane == 0u) s_inv = rsqrtf(tot / static_cast<float>(hidden) + eps);
    }
    __syncthreads();
    float inv = s_inv;

    const float4* wp = reinterpret_cast<const float4*>(norm_w + static_cast<size_t>(s) * hidden);
    float4* op = reinterpret_cast<float4*>(h_norm_out + (static_cast<size_t>(r) * hc_count + s) * hidden);
    if (h4 == 512u) {
        float4 w0 = wp[tid];
        op[tid] = make_float4(r0.x * inv * (1.0f + w0.x), r0.y * inv * (1.0f + w0.y), r0.z * inv * (1.0f + w0.z), r0.w * inv * (1.0f + w0.w));
        float4 w1 = wp[tid + 256u];
        op[tid + 256u] = make_float4(r1.x * inv * (1.0f + w1.x), r1.y * inv * (1.0f + w1.y), r1.z * inv * (1.0f + w1.z), r1.w * inv * (1.0f + w1.w));
    } else {
        for (uint32_t i = tid; i < h4; i += 256u) {
            float4 hv = hp[i], wv = wp[i];
            op[i] = make_float4(hv.x * inv * (1.0f + wv.x), hv.y * inv * (1.0f + wv.y), hv.z * inv * (1.0f + wv.z), hv.w * inv * (1.0f + wv.w));
        }
    }
}

// =================================================================================================
// 3. PLE Layer Gating & Dilated Depthwise Causal Conv1d (`k=4, dilation=3`)
// =================================================================================================

extern "C" __global__ void smalltide_qwen4_ple_gate_f32(
    float* __restrict__ gv_out,
    const float* __restrict__ key_normed,
    const float* __restrict__ query_normed,
    const float* __restrict__ value,
    uint32_t rows,
    uint32_t hc_count,
    uint32_t hidden
) {
    uint32_t s = blockIdx.x;
    uint32_t r = blockIdx.y;
    if (r >= rows || s >= hc_count) return;

    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    uint32_t n_warps = blockDim.x >> 5;
    uint32_t h4 = hidden >> 2;

    size_t hs_off = (static_cast<size_t>(r) * hc_count + s) * hidden;
    const float4* k4 = reinterpret_cast<const float4*>(key_normed + hs_off);
    const float4* q4 = reinterpret_cast<const float4*>(query_normed + hs_off);

    float acc = 0.0f;
    for (uint32_t i = tid; i < h4; i += blockDim.x) {
        float4 kv = k4[i];
        float4 qv = q4[i];
        acc = fmaf(kv.x, qv.x, fmaf(kv.y, qv.y, fmaf(kv.z, qv.z, fmaf(kv.w, qv.w, acc))));
    }

    __shared__ float s_warp[32];
    __shared__ float s_sig;
    acc = wave32_sum(acc);
    if (lane == 0u) s_warp[wid] = acc;
    __syncthreads();
    if (wid == 0u) {
        float v = (lane < n_warps) ? s_warp[lane] : 0.0f;
        float tot = wave32_sum(v);
        if (lane == 0u) {
            float raw = tot * rsqrtf(static_cast<float>(hidden));
            float sgn = (raw > 0.0f) ? 1.0f : ((raw < 0.0f) ? -1.0f : 0.0f);
            float g = sqrtf(fmaxf(fabsf(raw), 1e-6f)) * sgn;
            s_sig = sigmoid_f32(g);
        }
    }
    __syncthreads();
    float sig = s_sig;

    const float4* v4 = reinterpret_cast<const float4*>(value + static_cast<size_t>(r) * hidden);
    float4* o4 = reinterpret_cast<float4*>(gv_out + hs_off);
    for (uint32_t i = tid; i < h4; i += blockDim.x) {
        float4 vv = v4[i];
        o4[i] = make_float4(vv.x * sig, vv.y * sig, vv.z * sig, vv.w * sig);
    }
}

extern "C" __global__ void smalltide_qwen4_ple_conv_add_f32(
    float* __restrict__ hyper,
    float* __restrict__ state,
    const float* __restrict__ gv,
    const float* __restrict__ gv_norm,
    const float* __restrict__ weight,
    float* __restrict__ hist,
    uint32_t dim,
    uint32_t rows
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim) return;

    float s[9];
    #pragma unroll
    for (uint32_t i = 0u; i < 9u; ++i) {
        s[i] = state[static_cast<size_t>(i) * dim + c];
        if (hist != nullptr) hist[static_cast<size_t>(i) * dim + c] = s[i];
    }

    float4 w = reinterpret_cast<const float4*>(weight)[c];
    for (uint32_t r = 0u; r < rows; ++r) {
        size_t off = static_cast<size_t>(r) * dim + c;
        float xn = gv_norm[off];
        if (hist != nullptr) hist[static_cast<size_t>(9u + r) * dim + c] = xn;
        float y = fmaf(s[0], w.x, fmaf(s[3], w.y, fmaf(s[6], w.z, xn * w.w)));
        float sy = y / (1.0f + expf(-y));
        hyper[off] += gv[off] + sy;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) s[i] = s[i + 1u];
        s[8] = xn;
    }

    #pragma unroll
    for (uint32_t i = 0u; i < 9u; ++i) {
        state[static_cast<size_t>(i) * dim + c] = s[i];
    }
}

// =================================================================================================
// 4. Gated DeltaNet (GDN): Causal Conv1d+SiLU, Gate, Zero-Barrier Wave32 Recurrence, RMSNormGated
// =================================================================================================

extern "C" __global__ void smalltide_qwen4_gdn_conv1d_silu_f32(
    float* __restrict__ out,
    float* __restrict__ state,
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ hist,
    uint32_t dim,
    uint32_t rows
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim) return;

    float s0 = state[0u * dim + c];
    float s1 = state[1u * dim + c];
    float s2 = state[2u * dim + c];
    if (hist != nullptr) {
        hist[0u * dim + c] = s0;
        hist[1u * dim + c] = s1;
        hist[2u * dim + c] = s2;
    }
    float4 w = reinterpret_cast<const float4*>(weight)[c];

    for (uint32_t r = 0u; r < rows; ++r) {
        size_t off = static_cast<size_t>(r) * dim + c;
        float xv = x[off];
        if (hist != nullptr) hist[static_cast<size_t>(3u + r) * dim + c] = xv;
        float y = fmaf(s0, w.x, fmaf(s1, w.y, fmaf(s2, w.z, xv * w.w)));
        out[off] = y / (1.0f + expf(-y));
        s0 = s1;
        s1 = s2;
        s2 = xv;
    }
    state[0u * dim + c] = s0;
    state[1u * dim + c] = s1;
    state[2u * dim + c] = s2;
}

extern "C" __global__ void smalltide_qwen4_gdn_conv1d_silu_prefill_f32(
    float* __restrict__ out,
    const float* __restrict__ state_in,
    const float* __restrict__ x,
    const float* __restrict__ weight,
    uint32_t dim,
    uint32_t rows
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t r0 = blockIdx.y * 64u;
    if (c >= dim || r0 >= rows) return;
    uint32_t r_end = min(rows, r0 + 64u);

    float s0, s1, s2;
    if (r0 == 0u) {
        s0 = state_in[0u * dim + c];
        s1 = state_in[1u * dim + c];
        s2 = state_in[2u * dim + c];
    } else {
        s0 = x[static_cast<size_t>(r0 - 3u) * dim + c];
        s1 = x[static_cast<size_t>(r0 - 2u) * dim + c];
        s2 = x[static_cast<size_t>(r0 - 1u) * dim + c];
    }
    float4 w = reinterpret_cast<const float4*>(weight)[c];

    for (uint32_t r = r0; r < r_end; ++r) {
        size_t off = static_cast<size_t>(r) * dim + c;
        float xv = x[off];
        float y = fmaf(s0, w.x, fmaf(s1, w.y, fmaf(s2, w.z, xv * w.w)));
        out[off] = y / (1.0f + expf(-y));
        s0 = s1;
        s1 = s2;
        s2 = xv;
    }
}

extern "C" __global__ void smalltide_qwen4_gdn_gate_f32(
    float* __restrict__ beta_out,
    float* __restrict__ g_out,
    const float* __restrict__ a_raw,
    const float* __restrict__ b_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    uint32_t num_v_heads,
    uint32_t rows
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = rows * num_v_heads;
    if (idx >= total) return;
    uint32_t h = idx % num_v_heads;
    float a = a_raw[idx] + dt_bias[h];
    float sp = (a > 20.0f) ? a : log1pf(expf(a));
    g_out[idx] = -expf(a_log[h]) * sp;
    beta_out[idx] = sigmoid_f32(b_raw[idx]);
}

// Fused causal Conv1d+SiLU + GDN gate (`beta`, `g`) in ONE launch (`rows <= 16`).
// Blocks `0 .. dim_blocks-1` run `conv1d_silu`; block `dim_blocks` runs `gdn_gate` concurrently on an idle CU!
// Grid: ((dim + 255)/256 + 1, 1, 1), Block: 256.
extern "C" __global__ void smalltide_qwen4_gdn_conv1d_silu_gate_f32(
    float* __restrict__ out,
    float* __restrict__ state,
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ hist,
    float* __restrict__ beta_out,
    float* __restrict__ g_out,
    const float* __restrict__ a_raw,
    const float* __restrict__ b_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    uint32_t dim,
    uint32_t num_v_heads,
    uint32_t rows
) {
    uint32_t dim_blocks = (dim + 255u) >> 8;
    if (blockIdx.x == dim_blocks) {
        uint32_t total = rows * num_v_heads;
        for (uint32_t idx = threadIdx.x; idx < total; idx += 256u) {
            uint32_t h = idx % num_v_heads;
            float a = a_raw[idx] + dt_bias[h];
            float sp = (a > 20.0f) ? a : log1pf(expf(a));
            g_out[idx] = -expf(a_log[h]) * sp;
            beta_out[idx] = sigmoid_f32(b_raw[idx]);
        }
        return;
    }
    uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (c >= dim) return;

    float s0 = state[0u * dim + c];
    float s1 = state[1u * dim + c];
    float s2 = state[2u * dim + c];
    if (hist != nullptr) {
        hist[0u * dim + c] = s0;
        hist[1u * dim + c] = s1;
        hist[2u * dim + c] = s2;
    }
    float4 w = reinterpret_cast<const float4*>(weight)[c];

    for (uint32_t r = 0u; r < rows; ++r) {
        size_t off = static_cast<size_t>(r) * dim + c;
        float xv = x[off];
        if (hist != nullptr) hist[static_cast<size_t>(3u + r) * dim + c] = xv;
        float y = fmaf(s0, w.x, fmaf(s1, w.y, fmaf(s2, w.z, xv * w.w)));
        out[off] = y / (1.0f + expf(-y));
        s0 = s1;
        s1 = s2;
        s2 = xv;
    }
    state[0u * dim + c] = s0;
    state[1u * dim + c] = s1;
    state[2u * dim + c] = s2;
}

extern "C" __global__ void smalltide_qwen4_gdn_recurrent_f32(
    float* __restrict__ out,
    float* __restrict__ state_out,
    const float* __restrict__ state_in,
    const float* __restrict__ qkv_conv,
    const float* __restrict__ beta,
    const float* __restrict__ g,
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    uint32_t rows
) {
    uint32_t hv = blockIdx.x;
    uint32_t v_blk = blockIdx.y;
    if (hv >= num_v_heads) return;

    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t v0 = v_blk * 16u + warp * 4u;
    uint32_t hk = hv / (num_v_heads / num_k_heads);

    const uint32_t key_dim = num_k_heads * 128u;
    const uint32_t val_dim = num_v_heads * 128u;
    const uint32_t qkv_stride = 2u * key_dim + val_dim;

    size_t s_head_base = static_cast<size_t>(hv) * 128u * 32u;
    const float4* sin4 = reinterpret_cast<const float4*>(state_in) + s_head_base;
    float4 s0 = sin4[static_cast<size_t>(v0 + 0u) * 32u + lane];
    float4 s1 = sin4[static_cast<size_t>(v0 + 1u) * 32u + lane];
    float4 s2 = sin4[static_cast<size_t>(v0 + 2u) * 32u + lane];
    float4 s3 = sin4[static_cast<size_t>(v0 + 3u) * 32u + lane];

    const float inv_sqrt_d = 0.08838834764831845f;

    for (uint32_t t = 0u; t < rows; ++t) {
        const float* row_ptr = qkv_conv + static_cast<size_t>(t) * qkv_stride;
        float4 qv = reinterpret_cast<const float4*>(row_ptr + static_cast<size_t>(hk) * 128u)[lane];
        float4 kv = reinterpret_cast<const float4*>(row_ptr + key_dim + static_cast<size_t>(hk) * 128u)[lane];

        float qsq = fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w)));
        float ksq = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w)));
        float q_inv = rsqrtf(wave32_sum(qsq) + 1e-6f) * inv_sqrt_d;
        float k_inv = rsqrtf(wave32_sum(ksq) + 1e-6f);
        qv.x *= q_inv; qv.y *= q_inv; qv.z *= q_inv; qv.w *= q_inv;
        kv.x *= k_inv; kv.y *= k_inv; kv.z *= k_inv; kv.w *= k_inv;

        float decay = expf(g[static_cast<size_t>(t) * num_v_heads + hv]);
        float bt = beta[static_cast<size_t>(t) * num_v_heads + hv];
        float4 vv = *reinterpret_cast<const float4*>(row_ptr + 2u * key_dim + static_cast<size_t>(hv) * 128u + v0);

        s0.x *= decay; s0.y *= decay; s0.z *= decay; s0.w *= decay;
        s1.x *= decay; s1.y *= decay; s1.z *= decay; s1.w *= decay;
        s2.x *= decay; s2.y *= decay; s2.z *= decay; s2.w *= decay;
        s3.x *= decay; s3.y *= decay; s3.z *= decay; s3.w *= decay;

        float m0 = wave32_sum(fmaf(s0.x, kv.x, fmaf(s0.y, kv.y, fmaf(s0.z, kv.z, s0.w * kv.w))));
        float m1 = wave32_sum(fmaf(s1.x, kv.x, fmaf(s1.y, kv.y, fmaf(s1.z, kv.z, s1.w * kv.w))));
        float m2 = wave32_sum(fmaf(s2.x, kv.x, fmaf(s2.y, kv.y, fmaf(s2.z, kv.z, s2.w * kv.w))));
        float m3 = wave32_sum(fmaf(s3.x, kv.x, fmaf(s3.y, kv.y, fmaf(s3.z, kv.z, s3.w * kv.w))));

        float d0 = (vv.x - m0) * bt;
        float d1 = (vv.y - m1) * bt;
        float d2 = (vv.z - m2) * bt;
        float d3 = (vv.w - m3) * bt;

        s0.x = fmaf(kv.x, d0, s0.x); s0.y = fmaf(kv.y, d0, s0.y); s0.z = fmaf(kv.z, d0, s0.z); s0.w = fmaf(kv.w, d0, s0.w);
        s1.x = fmaf(kv.x, d1, s1.x); s1.y = fmaf(kv.y, d1, s1.y); s1.z = fmaf(kv.z, d1, s1.z); s1.w = fmaf(kv.w, d1, s1.w);
        s2.x = fmaf(kv.x, d2, s2.x); s2.y = fmaf(kv.y, d2, s2.y); s2.z = fmaf(kv.z, d2, s2.z); s2.w = fmaf(kv.w, d2, s2.w);
        s3.x = fmaf(kv.x, d3, s3.x); s3.y = fmaf(kv.y, d3, s3.y); s3.z = fmaf(kv.z, d3, s3.z); s3.w = fmaf(kv.w, d3, s3.w);

        float o0 = wave32_sum(fmaf(s0.x, qv.x, fmaf(s0.y, qv.y, fmaf(s0.z, qv.z, s0.w * qv.w))));
        float o1 = wave32_sum(fmaf(s1.x, qv.x, fmaf(s1.y, qv.y, fmaf(s1.z, qv.z, s1.w * qv.w))));
        float o2 = wave32_sum(fmaf(s2.x, qv.x, fmaf(s2.y, qv.y, fmaf(s2.z, qv.z, s2.w * qv.w))));
        float o3 = wave32_sum(fmaf(s3.x, qv.x, fmaf(s3.y, qv.y, fmaf(s3.z, qv.z, s3.w * qv.w))));

        if (lane == 0u) {
            float* op = out + (static_cast<size_t>(t) * num_v_heads + hv) * 128u + v0;
            op[0] = o0; op[1] = o1; op[2] = o2; op[3] = o3;
        }
    }

    float4* sout4 = reinterpret_cast<float4*>(state_out) + s_head_base;
    sout4[static_cast<size_t>(v0 + 0u) * 32u + lane] = s0;
    sout4[static_cast<size_t>(v0 + 1u) * 32u + lane] = s1;
    sout4[static_cast<size_t>(v0 + 2u) * 32u + lane] = s2;
    sout4[static_cast<size_t>(v0 + 3u) * 32u + lane] = s3;
}

extern "C" __global__ void smalltide_qwen4_rmsnorm_gated_f32(
    float* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ z,
    const float* __restrict__ weight,
    uint32_t num_v_heads,
    uint32_t rows,
    float eps,
    uint32_t use_silu
) {
    uint32_t h = blockIdx.x;
    uint32_t r = blockIdx.y;
    if (r >= rows || h >= num_v_heads) return;

    uint32_t lane = threadIdx.x & 31u;
    size_t off4 = (static_cast<size_t>(r) * num_v_heads + h) * 32u + lane;
    float4 xv = reinterpret_cast<const float4*>(x)[off4];
    float4 zv = reinterpret_cast<const float4*>(z)[off4];
    float4 wv = reinterpret_cast<const float4*>(weight)[lane];

    float sq = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, xv.w * xv.w)));
    float inv = rsqrtf(wave32_sum(sq) * (1.0f / 128.0f) + eps);

    auto act = [&](float g) -> float {
        float s = sigmoid_f32(g);
        return use_silu ? (g * s) : s;
    };
    reinterpret_cast<float4*>(out)[off4] = make_float4(
        xv.x * inv * wv.x * act(zv.x),
        xv.y * inv * wv.y * act(zv.y),
        xv.z * inv * wv.z * act(zv.z),
        xv.w * inv * wv.w * act(zv.w)
    );
}

// =================================================================================================
// 5. Qwen Sparse Attention (QSA)
// =================================================================================================

#define QWEN4_KV_PAGE_POS 64u

extern "C" __global__ void smalltide_qwen4_qsa_prep_f32(
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    uint8_t* __restrict__ k_cache,
    float* __restrict__ k_scales,
    uint8_t* __restrict__ v_cache,
    float* __restrict__ v_scales,
    const float* __restrict__ qg_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const uint32_t* __restrict__ page_table,
    uint32_t n_q_heads,
    uint32_t n_kv_heads,
    uint32_t pos0,
    uint32_t rows,
    float log2_theta,
    float eps,
    const uint32_t* __restrict__ pos_thw,
    int32_t rope_delta
) {
    uint32_t b = blockIdx.x;
    uint32_t r = blockIdx.y;
    if (r >= rows) return;

    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    uint32_t pos = pos0 + r;

    __shared__ float s_buf[256];
    __shared__ float s_warp[2];
    __shared__ float s_val;

    if (b < n_q_heads) {
        uint32_t h = b;
        const float* qg_ptr = qg_in + (static_cast<size_t>(r) * n_q_heads + h) * 512u;
        float* g_ptr = gate_out + (static_cast<size_t>(r) * n_q_heads + h) * 256u;
        float4 qv = reinterpret_cast<const float4*>(qg_ptr)[tid];
        float4 gv = reinterpret_cast<const float4*>(qg_ptr + 256u)[tid];
        reinterpret_cast<float4*>(g_ptr)[tid] = gv;

        float sq = fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w)));
        sq = wave32_sum(sq);
        if (lane == 0u) s_warp[wid] = sq;
        __syncthreads();
        if (tid == 0u) s_val = rsqrtf((s_warp[0] + s_warp[1]) * (1.0f / 256.0f) + eps);
        __syncthreads();
        float inv = s_val;

        float4 nw = reinterpret_cast<const float4*>(q_norm_w)[tid];
        reinterpret_cast<float4*>(s_buf)[tid] = make_float4(
            qv.x * inv * (1.0f + nw.x),
            qv.y * inv * (1.0f + nw.y),
            qv.z * inv * (1.0f + nw.z),
            qv.w * inv * (1.0f + nw.w)
        );
        __syncthreads();

        if (tid < 32u) {
            float inv_freq = exp2f(-log2_theta * (2.0f * static_cast<float>(tid)) / 64.0f);
            float p_rope = (pos_thw != nullptr)
                ? static_cast<float>(pos_thw[static_cast<size_t>(r) * 3u + (tid % 3u)])
                : static_cast<float>(static_cast<int32_t>(pos) + rope_delta);
            float ang = p_rope * inv_freq;
            float cs, sn;
            sincosf(ang, &sn, &cs);
            float x0 = s_buf[tid];
            float x1 = s_buf[tid + 32u];
            s_buf[tid]       = x0 * cs - x1 * sn;
            s_buf[tid + 32u] = x1 * cs + x0 * sn;
        }
        __syncthreads();

        float* qo = q_out + (static_cast<size_t>(r) * n_q_heads + h) * 256u;
        reinterpret_cast<float4*>(qo)[tid] = reinterpret_cast<const float4*>(s_buf)[tid];
    } else {
        uint32_t kvh = b - n_q_heads;
        if (kvh >= n_kv_heads) return;

        const float* kp = k_in + (static_cast<size_t>(r) * n_kv_heads + kvh) * 256u;
        const float* vp = v_in + (static_cast<size_t>(r) * n_kv_heads + kvh) * 256u;
        float4 kv = reinterpret_cast<const float4*>(kp)[tid];
        float4 vv = reinterpret_cast<const float4*>(vp)[tid];

        float sq = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w)));
        sq = wave32_sum(sq);
        if (lane == 0u) s_warp[wid] = sq;
        __syncthreads();
        if (tid == 0u) s_val = rsqrtf((s_warp[0] + s_warp[1]) * (1.0f / 256.0f) + eps);
        __syncthreads();
        float inv = s_val;

        float4 nw = reinterpret_cast<const float4*>(k_norm_w)[tid];
        reinterpret_cast<float4*>(s_buf)[tid] = make_float4(
            kv.x * inv * (1.0f + nw.x),
            kv.y * inv * (1.0f + nw.y),
            kv.z * inv * (1.0f + nw.z),
            kv.w * inv * (1.0f + nw.w)
        );
        __syncthreads();

        if (tid < 32u) {
            float inv_freq = exp2f(-log2_theta * (2.0f * static_cast<float>(tid)) / 64.0f);
            float p_rope = (pos_thw != nullptr)
                ? static_cast<float>(pos_thw[static_cast<size_t>(r) * 3u + (tid % 3u)])
                : static_cast<float>(static_cast<int32_t>(pos) + rope_delta);
            float ang = p_rope * inv_freq;
            float cs, sn;
            sincosf(ang, &sn, &cs);
            float x0 = s_buf[tid];
            float x1 = s_buf[tid + 32u];
            s_buf[tid]       = x0 * cs - x1 * sn;
            s_buf[tid + 32u] = x1 * cs + x0 * sn;
        }
        __syncthreads();

        float4 kr = reinterpret_cast<const float4*>(s_buf)[tid];
        float kamax = fmaxf(fmaxf(fabsf(kr.x), fabsf(kr.y)), fmaxf(fabsf(kr.z), fabsf(kr.w)));
        float vamax = fmaxf(fmaxf(fabsf(vv.x), fabsf(vv.y)), fmaxf(fabsf(vv.z), fabsf(vv.w)));
        for (int off = 16; off > 0; off >>= 1) {
            kamax = fmaxf(kamax, __shfl_xor(kamax, off, 32));
            vamax = fmaxf(vamax, __shfl_xor(vamax, off, 32));
        }
        __shared__ float s_km[2], s_vm[2];
        if (lane == 0u) { s_km[wid] = kamax; s_vm[wid] = vamax; }
        __syncthreads();
        float ksc = fmaxf(fmaxf(s_km[0], s_km[1]) * (1.0f / 448.0f), 1e-12f);
        float vsc = fmaxf(fmaxf(s_vm[0], s_vm[1]) * (1.0f / 448.0f), 1e-12f);
        float kinv = 1.0f / ksc;
        float vinv = 1.0f / vsc;

        uint32_t phys_pos = page_table[pos / QWEN4_KV_PAGE_POS] * QWEN4_KV_PAGE_POS + (pos % QWEN4_KV_PAGE_POS);
        size_t head_slot = static_cast<size_t>(phys_pos) * n_kv_heads + kvh;
        if (tid == 0u) {
            k_scales[head_slot] = ksc;
            v_scales[head_slot] = vsc;
        }
        uint8_t* kd = k_cache + head_slot * 256u + tid * 4u;
        uint8_t* vd = v_cache + head_slot * 256u + tid * 4u;
        kd[0] = encode_fp8_e4m3fn(kr.x * kinv);
        kd[1] = encode_fp8_e4m3fn(kr.y * kinv);
        kd[2] = encode_fp8_e4m3fn(kr.z * kinv);
        kd[3] = encode_fp8_e4m3fn(kr.w * kinv);
        vd[0] = encode_fp8_e4m3fn(vv.x * vinv);
        vd[1] = encode_fp8_e4m3fn(vv.y * vinv);
        vd[2] = encode_fp8_e4m3fn(vv.z * vinv);
        vd[3] = encode_fp8_e4m3fn(vv.w * vinv);
    }
}

extern "C" __global__ void smalltide_qwen4_qsa_indexer_q_f32(
    float* __restrict__ iq_out,
    const float* __restrict__ index_qk,
    const float* __restrict__ q_ln_w,
    uint32_t pos0,
    uint32_t rows,
    float log2_theta,
    float eps,
    const uint32_t* __restrict__ pos_thw,
    int32_t rope_delta
) {
    uint32_t h = blockIdx.x;
    uint32_t r = blockIdx.y;
    if (h >= 4u || r >= rows) return;

    uint32_t lane = threadIdx.x & 31u;
    const float* src = index_qk + static_cast<size_t>(r) * 640u + static_cast<size_t>(h) * 128u;
    float4 v = reinterpret_cast<const float4*>(src)[lane];
    float sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
    float inv = rsqrtf(wave32_sum(sq) * (1.0f / 128.0f) + eps);
    float4 w = reinterpret_cast<const float4*>(q_ln_w)[lane];

    __shared__ float s_q[128];
    reinterpret_cast<float4*>(s_q)[lane] = make_float4(
        v.x * inv * (1.0f + w.x),
        v.y * inv * (1.0f + w.y),
        v.z * inv * (1.0f + w.z),
        v.w * inv * (1.0f + w.w)
    );
    __syncthreads();

    float inv_freq = exp2f(-log2_theta * (2.0f * static_cast<float>(lane)) / 64.0f);
    float p_rope = (pos_thw != nullptr)
        ? static_cast<float>(pos_thw[static_cast<size_t>(r) * 3u + (lane % 3u)])
        : static_cast<float>(static_cast<int32_t>(pos0 + r) + rope_delta);
    float ang = p_rope * inv_freq;
    float cs, sn;
    sincosf(ang, &sn, &cs);
    float x0 = s_q[lane];
    float x1 = s_q[lane + 32u];
    s_q[lane]       = x0 * cs - x1 * sn;
    s_q[lane + 32u] = x1 * cs + x0 * sn;
    __syncthreads();

    float* dst = iq_out + (static_cast<size_t>(r) * 4u + h) * 128u;
    reinterpret_cast<float4*>(dst)[lane] = reinterpret_cast<const float4*>(s_q)[lane];
}

extern "C" __global__ void smalltide_qwen4_qsa_indexer_k_f32(
    _Float16* __restrict__ ik_comp,
    float* __restrict__ ik_tail,
    const float* __restrict__ index_qk,
    const float* __restrict__ k_ln_w,
    uint32_t pos0,
    uint32_t rows,
    float log2_theta,
    float eps,
    const uint32_t* __restrict__ pos_thw,
    int32_t rope_delta
) {
    uint32_t lane = threadIdx.x & 31u;
    float4 nw = reinterpret_cast<const float4*>(k_ln_w)[lane];
    float4 t0 = reinterpret_cast<const float4*>(ik_tail + 0u * 128u)[lane];
    float4 t1 = reinterpret_cast<const float4*>(ik_tail + 1u * 128u)[lane];
    float4 t2 = reinterpret_cast<const float4*>(ik_tail + 2u * 128u)[lane];
    float4 t3 = reinterpret_cast<const float4*>(ik_tail + 3u * 128u)[lane];

    __shared__ float s_k[128];
    float inv_freq = exp2f(-log2_theta * (2.0f * static_cast<float>(lane)) / 64.0f);

    for (uint32_t r = 0u; r < rows; ++r) {
        uint32_t pos = pos0 + r;
        uint32_t slot = pos & 3u;
        float4 kv = reinterpret_cast<const float4*>(index_qk + static_cast<size_t>(r) * 640u + 512u)[lane];
        if (slot == 0u) t0 = kv;
        else if (slot == 1u) t1 = kv;
        else if (slot == 2u) t2 = kv;
        else t3 = kv;

        if (slot == 3u) {
            uint32_t grp = pos >> 2;
            float4 m = make_float4(
                0.25f * (t0.x + t1.x + t2.x + t3.x),
                0.25f * (t0.y + t1.y + t2.y + t3.y),
                0.25f * (t0.z + t1.z + t2.z + t3.z),
                0.25f * (t0.w + t1.w + t2.w + t3.w)
            );
            float sq = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, m.w * m.w)));
            float inv = rsqrtf(wave32_sum(sq) * (1.0f / 128.0f) + eps);
            reinterpret_cast<float4*>(s_k)[lane] = make_float4(
                m.x * inv * (1.0f + nw.x),
                m.y * inv * (1.0f + nw.y),
                m.z * inv * (1.0f + nw.z),
                m.w * inv * (1.0f + nw.w)
            );
            __syncthreads();

            float p_rope = (pos_thw != nullptr)
                ? static_cast<float>(pos_thw[static_cast<size_t>(r >= 3u ? (r - 3u) : 0u) * 3u + (lane % 3u)])
                : static_cast<float>(static_cast<int32_t>(grp * 4u) + rope_delta);
            float ang = p_rope * inv_freq;
            float cs, sn;
            sincosf(ang, &sn, &cs);
            float x0 = s_k[lane];
            float x1 = s_k[lane + 32u];
            s_k[lane]       = x0 * cs - x1 * sn;
            s_k[lane + 32u] = x1 * cs + x0 * sn;
            __syncthreads();

            float4 out4 = reinterpret_cast<const float4*>(s_k)[lane];
            _Float16* dst = ik_comp + static_cast<size_t>(grp) * 128u + lane * 4u;
            dst[0] = static_cast<_Float16>(out4.x);
            dst[1] = static_cast<_Float16>(out4.y);
            dst[2] = static_cast<_Float16>(out4.z);
            dst[3] = static_cast<_Float16>(out4.w);
        }
    }

    reinterpret_cast<float4*>(ik_tail + 0u * 128u)[lane] = t0;
    reinterpret_cast<float4*>(ik_tail + 1u * 128u)[lane] = t1;
    reinterpret_cast<float4*>(ik_tail + 2u * 128u)[lane] = t2;
    reinterpret_cast<float4*>(ik_tail + 3u * 128u)[lane] = t3;
}

extern "C" __global__ void smalltide_qwen4_qsa_indexer_score_f32(
    float* __restrict__ scores_out,
    const float* __restrict__ iq,
    const _Float16* __restrict__ ik_comp,
    uint32_t pos0,
    uint32_t rows,
    uint32_t score_stride
) {
    uint32_t r = blockIdx.y;
    if (r >= rows) return;
    uint32_t complete_groups = (pos0 + r + 1u) >> 2;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t g = blockIdx.x * 8u + warp;
    if (g >= complete_groups) return;

    const _Float16* kp = ik_comp + static_cast<size_t>(g) * 128u + lane * 4u;
    float4 kv = make_float4(static_cast<float>(kp[0]), static_cast<float>(kp[1]), static_cast<float>(kp[2]), static_cast<float>(kp[3]));

    const float4* iq4 = reinterpret_cast<const float4*>(iq + static_cast<size_t>(r) * 4u * 128u);
    float total = 0.0f;
    #pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
        float4 qv = iq4[h * 32u + lane];
        float d = wave32_sum(fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w))));
        total += fmaxf(d, 0.0f);
    }
    if (lane == 0u) {
        scores_out[static_cast<size_t>(r) * score_stride + g] = total * 0.08838834764831845f;
    }
}

extern "C" __global__ void smalltide_qwen4_qsa_topk_groups_f32(
    uint32_t* __restrict__ topk_out,
    const float* __restrict__ scores,
    uint32_t pos0,
    uint32_t rows,
    uint32_t score_stride,
    uint32_t budget_groups
) {
    uint32_t r = blockIdx.x;
    if (r >= rows) return;
    uint32_t complete_groups = (pos0 + r + 1u) >> 2;
    if (complete_groups <= budget_groups) return;

    const float* sc = scores + static_cast<size_t>(r) * score_stride;
    uint32_t* dst = topk_out + static_cast<size_t>(r) * budget_groups;
    uint32_t tid = threadIdx.x;

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_remain;
    __shared__ uint32_t s_write;

    if (tid == 0u) {
        s_prefix = 0u;
        s_remain = budget_groups;
        s_write = 0u;
    }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[tid] = 0u;
        __syncthreads();

        uint32_t mask = (shift == 24) ? 0u : (~((1u << (shift + 8)) - 1u));
        uint32_t pfx = s_prefix;
        for (uint32_t g = tid; g < complete_groups; g += 256u) {
            uint32_t bits = __float_as_uint(sc[g]);
            if ((bits & mask) == pfx) {
                uint32_t bucket = (bits >> shift) & 0xFFu;
                atomicAdd(&s_hist[bucket], 1u);
            }
        }
        __syncthreads();

        if (tid == 0u) {
            uint32_t rem = s_remain;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                uint32_t cnt = s_hist[b];
                if (cnt >= rem) {
                    chosen = static_cast<uint32_t>(b);
                    break;
                }
                rem -= cnt;
            }
            s_prefix = pfx | (chosen << shift);
            s_remain = rem;
        }
        __syncthreads();
    }

    uint32_t thresh = s_prefix;
    for (uint32_t g = tid; g < complete_groups; g += 256u) {
        if (__float_as_uint(sc[g]) > thresh) {
            uint32_t idx = atomicAdd(&s_write, 1u);
            if (idx < budget_groups) dst[idx] = g;
        }
    }
    __syncthreads();
    for (uint32_t g = tid; g < complete_groups; g += 256u) {
        if (__float_as_uint(sc[g]) == thresh) {
            uint32_t idx = atomicAdd(&s_write, 1u);
            if (idx < budget_groups) dst[idx] = g;
        }
    }
}

extern "C" __global__ void smalltide_qwen4_qsa_attn_split_f32(
    float* __restrict__ out,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const uint8_t* __restrict__ k_cache,
    const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_cache,
    const float* __restrict__ v_scales,
    const uint32_t* __restrict__ page_table,
    const uint32_t* __restrict__ topk_groups,
    uint32_t n_q_heads,
    uint32_t n_kv_heads,
    uint32_t pos0,
    uint32_t rows,
    uint32_t budget_groups,
    uint32_t num_splits
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t qh = blockIdx.x * 4u + warp;
    uint32_t r = blockIdx.y;
    uint32_t sp = blockIdx.z;
    if (qh >= n_q_heads || r >= rows || sp >= num_splits) return;

    uint32_t kvh = qh / (n_q_heads / n_kv_heads);
    uint32_t pos = pos0 + r;
    uint32_t complete_groups = (pos + 1u) >> 2;
    bool is_sparse = (topk_groups != nullptr) && (complete_groups > budget_groups);
    uint32_t tail_start = complete_groups << 2;
    uint32_t tail_len = (pos + 1u) - tail_start;
    uint32_t n_keys = is_sparse ? (budget_groups * 4u + tail_len) : (pos + 1u);

    uint32_t k_per_sp = (n_keys + num_splits - 1u) / num_splits;
    uint32_t k_beg = sp * k_per_sp;
    uint32_t k_end = min(k_beg + k_per_sp, n_keys);

    const float4* q4p = reinterpret_cast<const float4*>(q + (static_cast<size_t>(r) * n_q_heads + qh) * 256u);
    const float4 q0 = q4p[lane];
    const float4 q1 = q4p[lane + 32u];
    const float scale = 0.0625f;

    float m_cur = -1e30f;
    float l_cur = 0.0f;
    float4 o0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 o1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const uint32_t* tg_row = is_sparse ? (topk_groups + static_cast<size_t>(r) * budget_groups) : nullptr;

    for (uint32_t ki = k_beg; ki < k_end; ++ki) {
        uint32_t kv_pos;
        if (is_sparse) {
            uint32_t sparse_main = budget_groups * 4u;
            if (ki < sparse_main) {
                kv_pos = (tg_row[ki >> 2] << 2) | (ki & 3u);
            } else {
                kv_pos = tail_start + (ki - sparse_main);
            }
        } else {
            kv_pos = ki;
        }

        uint32_t phys_pos = page_table[kv_pos / QWEN4_KV_PAGE_POS] * QWEN4_KV_PAGE_POS + (kv_pos % QWEN4_KV_PAGE_POS);
        size_t head_slot = static_cast<size_t>(phys_pos) * n_kv_heads + kvh;

        const uint32_t* kp = reinterpret_cast<const uint32_t*>(k_cache + head_slot * 256u);
        const uint32_t* vp = reinterpret_cast<const uint32_t*>(v_cache + head_slot * 256u);
        float4 k0 = decode_fp8x4(kp[lane]);
        float4 k1 = decode_fp8x4(kp[lane + 32u]);
        float4 v0 = decode_fp8x4(vp[lane]);
        float4 v1 = decode_fp8x4(vp[lane + 32u]);
        float ksc = k_scales[head_slot];
        float vsc = v_scales[head_slot];

        float dot = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y, fmaf(q0.z, k0.z, q0.w * k0.w)));
        dot = fmaf(q1.x, k1.x, fmaf(q1.y, k1.y, fmaf(q1.z, k1.z, fmaf(q1.w, k1.w, dot))));
        float logit = wave32_sum(dot) * ksc * scale;

        float m_new = fmaxf(m_cur, logit);
        float alpha = expf(m_cur - m_new);
        float p = expf(logit - m_new);
        float pv = p * vsc;

        o0.x = fmaf(pv, v0.x, o0.x * alpha);
        o0.y = fmaf(pv, v0.y, o0.y * alpha);
        o0.z = fmaf(pv, v0.z, o0.z * alpha);
        o0.w = fmaf(pv, v0.w, o0.w * alpha);
        o1.x = fmaf(pv, v1.x, o1.x * alpha);
        o1.y = fmaf(pv, v1.y, o1.y * alpha);
        o1.z = fmaf(pv, v1.z, o1.z * alpha);
        o1.w = fmaf(pv, v1.w, o1.w * alpha);
        l_cur = l_cur * alpha + p;
        m_cur = m_new;
    }

    if (num_splits == 1u) {
        float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
        const float4* gp = reinterpret_cast<const float4*>(gate + (static_cast<size_t>(r) * n_q_heads + qh) * 256u);
        float4 g0 = gp[lane], g1 = gp[lane + 32u];
        float4* op = reinterpret_cast<float4*>(out + (static_cast<size_t>(r) * n_q_heads + qh) * 256u);
        op[lane] = make_float4(
            o0.x * inv_l * sigmoid_f32(g0.x),
            o0.y * inv_l * sigmoid_f32(g0.y),
            o0.z * inv_l * sigmoid_f32(g0.z),
            o0.w * inv_l * sigmoid_f32(g0.w)
        );
        op[lane + 32u] = make_float4(
            o1.x * inv_l * sigmoid_f32(g1.x),
            o1.y * inv_l * sigmoid_f32(g1.y),
            o1.z * inv_l * sigmoid_f32(g1.z),
            o1.w * inv_l * sigmoid_f32(g1.w)
        );
    } else {
        size_t pidx = (static_cast<size_t>(r) * n_q_heads + qh) * num_splits + sp;
        float4* pop = reinterpret_cast<float4*>(part_o + pidx * 256u);
        pop[lane] = o0;
        pop[lane + 32u] = o1;
        if (lane == 0u) {
            part_m[pidx] = m_cur;
            part_l[pidx] = l_cur;
        }
    }
}

extern "C" __global__ void smalltide_qwen4_qsa_attn_reduce_f32(
    float* __restrict__ out,
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ gate,
    uint32_t n_q_heads,
    uint32_t rows,
    uint32_t num_splits
) {
    uint32_t qh = blockIdx.x;
    uint32_t r = blockIdx.y;
    if (qh >= n_q_heads || r >= rows) return;
    uint32_t tid = threadIdx.x;

    size_t base = (static_cast<size_t>(r) * n_q_heads + qh) * num_splits;
    float m_max = -1e30f;
    for (uint32_t s = 0u; s < num_splits; ++s) {
        if (part_l[base + s] > 0.0f) m_max = fmaxf(m_max, part_m[base + s]);
    }

    float l_tot = 0.0f;
    float4 o_tot = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t s = 0u; s < num_splits; ++s) {
        float ls = part_l[base + s];
        if (ls <= 0.0f) continue;
        float w = expf(part_m[base + s] - m_max);
        float4 os = reinterpret_cast<const float4*>(part_o + (base + s) * 256u)[tid];
        o_tot.x = fmaf(w, os.x, o_tot.x);
        o_tot.y = fmaf(w, os.y, o_tot.y);
        o_tot.z = fmaf(w, os.z, o_tot.z);
        o_tot.w = fmaf(w, os.w, o_tot.w);
        l_tot += w * ls;
    }

    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    float4 gv = reinterpret_cast<const float4*>(gate + (static_cast<size_t>(r) * n_q_heads + qh) * 256u)[tid];
    reinterpret_cast<float4*>(out + (static_cast<size_t>(r) * n_q_heads + qh) * 256u)[tid] = make_float4(
        o_tot.x * inv_l * sigmoid_f32(gv.x),
        o_tot.y * inv_l * sigmoid_f32(gv.y),
        o_tot.z * inv_l * sigmoid_f32(gv.z),
        o_tot.w * inv_l * sigmoid_f32(gv.w)
    );
}

// =================================================================================================
// 6. MoE: 256-Expert Softmax Top-8 Router, 256-Expert GPU Row Grouper, Shared Expert Gate Add
// =================================================================================================

extern "C" __global__ void smalltide_qwen4_router_softmax_topk8_f32(
    uint32_t* __restrict__ route,
    const float* __restrict__ logits,
    uint32_t num_experts,
    uint32_t rows,
    uint32_t row_stride_words,
    uint32_t norm_topk_prob
) {
    uint32_t r = blockIdx.x;
    if (r >= rows) return;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;

    __shared__ float s_warp[8];
    __shared__ float s_max;
    __shared__ float s_sum;

    float lg = (tid < num_experts) ? logits[static_cast<size_t>(r) * num_experts + tid] : -1e30f;

    float wmax = lg;
    for (int off = 16; off > 0; off >>= 1) wmax = fmaxf(wmax, __shfl_xor(wmax, off, 32));
    if (lane == 0u) s_warp[wid] = wmax;
    __syncthreads();
    if (tid == 0u) {
        float m = s_warp[0];
        for (uint32_t w = 1u; w < 8u; ++w) m = fmaxf(m, s_warp[w]);
        s_max = m;
    }
    __syncthreads();

    float ex = (tid < num_experts) ? expf(lg - s_max) : 0.0f;
    float wsum = wave32_sum(ex);
    if (lane == 0u) s_warp[wid] = wsum;
    __syncthreads();
    if (tid == 0u) {
        float s = 0.0f;
        for (uint32_t w = 0u; w < 8u; ++w) s += s_warp[w];
        s_sum = (s > 0.0f) ? (1.0f / s) : 0.0f;
    }
    __syncthreads();

    float p = (tid < num_experts) ? (ex * s_sum) : -1.0f;

    __shared__ float s_wval[8];
    __shared__ uint32_t s_widx[8];
    __shared__ uint32_t s_ids[8];
    __shared__ float s_wts[8];
    float cur_p = p;
    uint32_t my_id = tid;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        float bv = cur_p;
        uint32_t bi = my_id;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor(bv, off, 32);
            uint32_t oi = __shfl_xor(bi, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            s_wval[wid] = bv;
            s_widx[wid] = bi;
        }
        __syncthreads();
        if (tid == 0u) {
            float best_v = s_wval[0];
            uint32_t best_i = s_widx[0];
            #pragma unroll
            for (uint32_t w = 1u; w < 8u; ++w) {
                float ov = s_wval[w];
                uint32_t oi = s_widx[w];
                if (ov > best_v || (ov == best_v && oi < best_i)) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            s_ids[k] = best_i;
            s_wts[k] = best_v;
        }
        __syncthreads();
        if (my_id == s_ids[k]) cur_p = -1.0f;
    }

    if (tid < 8u) {
        float w = s_wts[tid];
        if (norm_topk_prob != 0u) {
            float tot = s_wts[0] + s_wts[1] + s_wts[2] + s_wts[3] + s_wts[4] + s_wts[5] + s_wts[6] + s_wts[7];
            if (tot > 1e-12f) w /= tot;
        }
        uint32_t* dst = route + static_cast<size_t>(r) * row_stride_words;
        dst[tid] = s_ids[tid];
        reinterpret_cast<float*>(dst + 8u)[tid] = w;
    }
}

extern "C" __global__ void smalltide_qwen4_moe_group_rows_256(
    uint32_t* __restrict__ work,
    uint32_t* __restrict__ pairs,
    const uint32_t* __restrict__ route,
    const uint32_t* __restrict__ slot_table,
    uint32_t rows,
    _Float16* __restrict__ x16,
    const float* __restrict__ x,
    uint32_t n_x
) {
    const uint32_t tid = threadIdx.x;
    if (n_x > 0u) {
        for (uint32_t i = tid; i < n_x; i += 256u) {
            x16[i] = static_cast<_Float16>(x[i]);
        }
    }

    __shared__ uint16_t s_pe[512];
    __shared__ uint32_t s_wsum[8], s_osum[8];
    __shared__ uint32_t s_tot_nw;

    const uint32_t np_total = rows * 8u;
    if (tid < np_total) s_pe[tid] = static_cast<uint16_t>(route[(tid >> 3) * 16u + (tid & 7u)]);
    if (tid + 256u < np_total) s_pe[tid + 256u] = static_cast<uint16_t>(route[((tid + 256u) >> 3) * 16u + ((tid + 256u) & 7u)]);
    __syncthreads();

    uint32_t slot = slot_table[tid];
    uint32_t cnt = 0u, nw = 0u;
    uint64_t hit_mask = 0ull;
    if (slot != 0xFFFFFFFFu) {
        if (np_total <= 64u) {
            for (uint32_t q = 0u; q < np_total; ++q) {
                if (s_pe[q] == tid) hit_mask |= (1ull << q);
            }
            cnt = static_cast<uint32_t>(__popcll(hit_mask));
        } else {
            for (uint32_t q = 0u; q < np_total; ++q) {
                if (s_pe[q] == tid) ++cnt;
            }
        }
        nw = (cnt + 15u) >> 4;
    }

    const uint32_t lane = tid & 31u, wid = tid >> 5;
    uint32_t w_inc = nw, o_inc = cnt;
    #pragma unroll
    for (uint32_t d = 1u; d < 32u; d <<= 1u) {
        uint32_t w_up = __shfl_up(w_inc, d, 32);
        uint32_t o_up = __shfl_up(o_inc, d, 32);
        if (lane >= d) { w_inc += w_up; o_inc += o_up; }
    }
    if (lane == 31u) { s_wsum[wid] = w_inc; s_osum[wid] = o_inc; }
    uint32_t wi0 = w_inc - nw;
    uint32_t off = o_inc - cnt;
    __syncthreads();

    if (tid == 0u) {
        uint32_t wt = 0u, ot = 0u;
        for (uint32_t w = 0u; w < 8u; ++w) {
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
    if (cnt > 0u) {
        uint32_t dst = off;
        if (np_total <= 64u) {
            uint64_t m = hit_mask;
            while (m != 0ull) {
                uint32_t q = static_cast<uint32_t>(__ffsll(static_cast<long long>(m)) - 1);
                pairs[dst++] = q;
                m &= m - 1ull;
            }
        } else {
            for (uint32_t q = 0u; q < np_total; ++q) {
                if (s_pe[q] == tid) pairs[dst++] = q;
            }
        }
        for (uint32_t p = 0u; p < cnt; p += 16u) {
            uint32_t k = wi0 + (p >> 4);
            work[k * 4u + 0u] = slot;
            work[k * 4u + 1u] = off + p;
            work[k * 4u + 2u] = min(16u, cnt - p);
            work[k * 4u + 3u] = 0u;
        }
    }

    uint32_t cap = (rows <= 16u) ? (rows * 8u) : 256u;
    uint32_t tot_nw = s_tot_nw;
    for (uint32_t k = tot_nw + tid; k < cap; k += 256u) {
        work[k * 4u + 0u] = 0u;
        work[k * 4u + 1u] = 0u;
        work[k * 4u + 2u] = 0u;
        work[k * 4u + 3u] = 0u;
    }
}

extern "C" __global__ void smalltide_qwen4_shared_gate_add_f32(
    float* __restrict__ out,
    const float* __restrict__ routed,
    const float* __restrict__ shared,
    const float* __restrict__ gate_scalar,
    uint32_t rows,
    uint32_t hidden
) {
    uint32_t d4 = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t r = blockIdx.y;
    uint32_t h4 = hidden >> 2;
    if (r >= rows || d4 >= h4) return;
    float s = sigmoid_f32(gate_scalar[static_cast<size_t>(r) * 16u]);
    size_t idx = static_cast<size_t>(r) * h4 + d4;
    float4 rv = reinterpret_cast<const float4*>(routed)[idx];
    float4 sv = reinterpret_cast<const float4*>(shared)[idx];
    reinterpret_cast<float4*>(out)[idx] = make_float4(
        fmaf(s, sv.x, rv.x),
        fmaf(s, sv.y, rv.y),
        fmaf(s, sv.z, rv.z),
        fmaf(s, sv.w, rv.w)
    );
}

extern "C" __global__ void smalltide_qwen4_moe_group_prefill_256(
    uint32_t* __restrict__ desc,
    const uint32_t* __restrict__ route,
    const uint32_t* __restrict__ slot_table,
    uint32_t rows,
    uint32_t item_pairs,
    uint32_t pairs_off_u32,
    uint32_t max_work
) {
    uint32_t tid = threadIdx.x;
    __shared__ uint32_t s_cnt[256];
    __shared__ uint32_t s_off[256];
    __shared__ uint32_t s_cur[256];
    __shared__ uint32_t s_wi0[256];
    __shared__ uint32_t s_tot_nw;

    s_cnt[tid] = 0u;
    __syncthreads();

    uint32_t total_pairs = rows * 8u;
    for (uint32_t q = tid; q < total_pairs; q += 256u) {
        uint32_t r = q >> 3;
        uint32_t k = q & 7u;
        uint32_t e = route[r * 16u + k];
        if (e < 256u) {
            atomicAdd(&s_cnt[e], 1u);
        }
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t off = 0u;
        uint32_t nw = 0u;
        for (uint32_t e = 0u; e < 256u; ++e) {
            uint32_t c = s_cnt[e];
            uint32_t sl = slot_table[e];
            s_off[e] = off;
            s_cur[e] = off;
            s_wi0[e] = nw;
            if (c > 0u && sl != 0xFFFFFFFFu) {
                off += c;
                nw += (c + item_pairs - 1u) / item_pairs;
            }
        }
        s_tot_nw = nw;
    }
    __syncthreads();

    uint32_t* work = desc;
    uint32_t* pairs = desc + pairs_off_u32;

    uint32_t cnt = s_cnt[tid];
    uint32_t slot = slot_table[tid];
    if (cnt > 0u && slot != 0xFFFFFFFFu) {
        uint32_t off = s_off[tid];
        uint32_t wi = s_wi0[tid];
        for (uint32_t p = 0u; p < cnt; p += item_pairs, ++wi) {
            if (wi < max_work) {
                work[wi * 4u + 0u] = slot;
                work[wi * 4u + 1u] = off + p;
                work[wi * 4u + 2u] = min(item_pairs, cnt - p);
                work[wi * 4u + 3u] = 0u;
            }
        }
    }
    uint32_t tot_nw = s_tot_nw;
    for (uint32_t k = tot_nw + tid; k < max_work; k += 256u) {
        work[k * 4u + 0u] = 0u;
        work[k * 4u + 1u] = 0u;
        work[k * 4u + 2u] = 0u;
        work[k * 4u + 3u] = 0u;
    }

    for (uint32_t q = tid; q < total_pairs; q += 256u) {
        uint32_t r = q >> 3;
        uint32_t k = q & 7u;
        uint32_t e = route[r * 16u + k];
        if (e < 256u && slot_table[e] != 0xFFFFFFFFu) {
            uint32_t dst = atomicAdd(&s_cur[e], 1u);
            pairs[dst] = q;
        }
    }
}

extern "C" __global__ void smalltide_qwen4_hc_up_mix_reduce_fp8_f32(
    float* __restrict__ x_mixed,
    _Float16* __restrict__ x16_out,
    const float* __restrict__ hc_down,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scales,
    const float* __restrict__ h_norm,
    uint32_t rows,
    uint32_t hc_count,
    uint32_t hidden
) {
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t d = blockIdx.x * 4u + warp;
    if (d >= hidden) return;

    __shared__ __align__(16) float s_x[16][256];
    float inv_c = 1.0f / static_cast<float>(hc_count);
    uint32_t total_x = rows * 256u;
    for (uint32_t idx = tid; idx < total_x; idx += 128u) {
        float v = hc_down[idx] * inv_c;
        s_x[idx >> 8][idx & 255u] = v / (1.0f + expf(-v));
    }
    __syncthreads();

    float mix[16];
    #pragma unroll
    for (uint32_t r = 0u; r < 16u; ++r) mix[r] = 0.0f;

    for (uint32_t s = 0u; s < hc_count; ++s) {
        uint32_t wrow = s * hidden + d;
        uint2 w8 = reinterpret_cast<const uint2*>(w_fp8 + static_cast<size_t>(wrow) * 256u)[lane];
        float4 w0 = decode_fp8x4(w8.x);
        float4 w1 = decode_fp8x4(w8.y);
        float sc_w = row_scales[wrow];

        #pragma unroll
        for (uint32_t r = 0u; r < 16u; ++r) {
            if (r < rows) {
                const float4* x4 = reinterpret_cast<const float4*>(s_x[r]);
                float4 x0 = x4[lane * 2u + 0u];
                float4 x1 = x4[lane * 2u + 1u];
                float dot = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w0.z, x0.z, w0.w * x0.w)));
                dot = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, fmaf(w1.z, x1.z, fmaf(w1.w, x1.w, dot))));
                float u = wave32_sum(dot) * sc_w;
                if (lane == 0u) {
                    float hn = h_norm[(static_cast<size_t>(r) * hc_count + s) * hidden + d];
                    mix[r] = fmaf(sigmoid_f32(u), hn, mix[r]);
                }
            }
        }
    }

    if (lane == 0u) {
        for (uint32_t r = 0u; r < rows; ++r) {
            float xm = mix[r] * inv_c;
            size_t idx = static_cast<size_t>(r) * hidden + d;
            x_mixed[idx] = xm;
            if (x16_out != nullptr) x16_out[idx] = static_cast<_Float16>(xm);
        }
    }
}

// Template-specialized 1-row-per-block coalesced FP32 HC down+inject for RDNA 4 (`rows <= 16`).
// Launches 272 blocks (4.25 blocks/CU on RX 9070 XT = 100% CU saturation!) with 2x upfront uint4
// weight prefetch for k_cols == 8192 (k16 == 512 == 2 * 256 threads).
template <uint32_t R>
__device__ __forceinline__ void hc_down_inj_row_block_hip(
    float* __restrict__ y_down,
    float* __restrict__ y_inj,
    const float* __restrict__ x,
    const uint8_t* __restrict__ wp,
    float sc,
    bool is_inj,
    uint32_t row_w,
    uint32_t n_down,
    uint32_t n_inj,
    uint32_t k_cols
) {
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    float acc[R];
    #pragma unroll
    for (uint32_t r = 0u; r < R; ++r) acc[r] = 0.0f;

    uint32_t k16 = k_cols >> 4;
    const uint4* w4 = reinterpret_cast<const uint4*>(wp);
    auto accum_w = [&](uint4 wv, uint32_t x4_off) {
        float4 f0 = decode_fp8x4(wv.x);
        float4 f1 = decode_fp8x4(wv.y);
        float4 f2 = decode_fp8x4(wv.z);
        float4 f3 = decode_fp8x4(wv.w);
        #pragma unroll
        for (uint32_t r = 0u; r < R; ++r) {
            const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * k_cols) + x4_off;
            float4 x0 = xp[0u];
            float4 x1 = xp[1u];
            float4 x2 = xp[2u];
            float4 x3 = xp[3u];
            float s = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, fmaf(f0.z, x0.z, f0.w * x0.w)));
            s = fmaf(f1.x, x1.x, fmaf(f1.y, x1.y, fmaf(f1.z, x1.z, fmaf(f1.w, x1.w, s))));
            s = fmaf(f2.x, x2.x, fmaf(f2.y, x2.y, fmaf(f2.z, x2.z, fmaf(f2.w, x2.w, s))));
            s = fmaf(f3.x, x3.x, fmaf(f3.y, x3.y, fmaf(f3.z, x3.z, fmaf(f3.w, x3.w, s))));
            acc[r] += s;
        }
    };

    if (k16 == 512u) {
        uint4 wv0 = w4[tid];
        uint4 wv1 = w4[tid + 256u];
        accum_w(wv0, tid << 2);
        accum_w(wv1, (tid + 256u) << 2);
    } else {
        for (uint32_t i = tid; i < k16; i += 256u) {
            accum_w(w4[i], i << 2);
        }
    }

    __shared__ float s_red[R][8];
    #pragma unroll
    for (uint32_t r = 0u; r < R; ++r) {
        float ws = wave32_sum(acc[r]);
        if (lane == 0u) s_red[r][wid] = ws;
    }
    __syncthreads();

    if (tid < R) {
        float tot = (s_red[tid][0] + s_red[tid][1]) + (s_red[tid][2] + s_red[tid][3])
                  + (s_red[tid][4] + s_red[tid][5]) + (s_red[tid][6] + s_red[tid][7]);
        if (is_inj) {
            y_inj[static_cast<size_t>(tid) * n_inj + row_w] = tot * sc;
        } else {
            y_down[static_cast<size_t>(tid) * n_down + row_w] = tot * sc;
        }
    }
}

// Interleave-2 HC down+inject: one block computes two adjacent output rows,
// loading x once per k-chunk and reusing it for both rows. Measured on gfx1200
// (bench/rdna4/hc_down_variants.hip, bitwise vs previous paths): rows=2..8
// 1.1-2.7x faster than template/generic; rows=1 keeps the template path.
// Caller guarantees rows>=2 and even n_down/n_inj (pairs never cross the
// down/inj boundary); odd blocks exit immediately.
__device__ __forceinline__ void hc_down_inj_pair_hip(
    float* __restrict__ y_down,
    float* __restrict__ y_inj,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_down,
    const float* __restrict__ sc_down,
    const uint8_t* __restrict__ w_inj,
    const float* __restrict__ sc_inj,
    uint32_t rows,
    uint32_t n_down,
    uint32_t n_inj,
    uint32_t k_cols,
    uint32_t row_base
) {
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    bool is_inj = (row_base >= n_down);
    uint32_t n_lim = is_inj ? n_inj : n_down;
    uint32_t row_loc = is_inj ? (row_base - n_down) : row_base;
    const uint8_t* wmat = is_inj ? w_inj : w_down;
    const float* scv = is_inj ? sc_inj : sc_down;
    float* yout = is_inj ? y_inj : y_down;

    float acc[2][8];
    #pragma unroll
    for (int j = 0; j < 2; ++j)
        #pragma unroll
        for (int r = 0; r < 8; ++r) acc[j][r] = 0.0f;

    uint32_t k16 = k_cols >> 4;
    for (uint32_t i = tid; i < k16; i += 256u) {
        uint4 wv[2];
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            wv[j] = reinterpret_cast<const uint4*>(wmat + static_cast<size_t>(row_loc + j) * k_cols)[i];
        uint32_t x4_off = i << 2;
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            if (r < rows) {
                const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * k_cols) + x4_off;
                float4 x0 = xp[0u], x1 = xp[1u], x2 = xp[2u], x3 = xp[3u];
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float4 f0 = decode_fp8x4(wv[j].x);
                    float4 f1 = decode_fp8x4(wv[j].y);
                    float4 f2 = decode_fp8x4(wv[j].z);
                    float4 f3 = decode_fp8x4(wv[j].w);
                    float s = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, fmaf(f0.z, x0.z, f0.w * x0.w)));
                    s = fmaf(f1.x, x1.x, fmaf(f1.y, x1.y, fmaf(f1.z, x1.z, fmaf(f1.w, x1.w, s))));
                    s = fmaf(f2.x, x2.x, fmaf(f2.y, x2.y, fmaf(f2.z, x2.z, fmaf(f2.w, x2.w, s))));
                    s = fmaf(f3.x, x3.x, fmaf(f3.y, x3.y, fmaf(f3.z, x3.z, f3.w * x3.w + s)));
                    acc[j][r] += s;
                }
            }
        }
    }

    __shared__ float s_red[2][8][8];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            if (r < rows) {
                float ws = wave32_sum(acc[j][r]);
                if (lane == 0u) s_red[j][r][wid] = ws;
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (tid < rows && (row_loc + j) < n_lim) {
            float tot = s_red[j][tid][0] + s_red[j][tid][1] + s_red[j][tid][2] + s_red[j][tid][3]
                      + s_red[j][tid][4] + s_red[j][tid][5] + s_red[j][tid][6] + s_red[j][tid][7];
            yout[static_cast<size_t>(tid) * n_lim + row_loc + j] = tot * scv[row_loc + j];
        }
    }
}

extern "C" __global__ void smalltide_qwen4_hc_down_inj_fp8_f32(
    float* __restrict__ y_down,
    float* __restrict__ y_inj,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_down,
    const float* __restrict__ sc_down,
    const uint8_t* __restrict__ w_inj,
    const float* __restrict__ sc_inj,
    uint32_t rows,
    uint32_t n_down,
    uint32_t n_inj,
    uint32_t k_cols
) {
    uint32_t b = blockIdx.x;
    bool is_inj = (b >= n_down);
    uint32_t row_w = is_inj ? (b - n_down) : b;
    if (is_inj && row_w >= n_inj) return;

    // Interleave-2 path for multi-row batches (measured 1.1-2.7x on gfx1200);
    // odd blocks exit, even blocks compute the pair. Falls back to the
    // template/generic paths below for rows==1 or odd n_down/n_inj shapes.
    if (rows >= 2u && (n_down & 1u) == 0u && (n_inj & 1u) == 0u) {
        if ((b & 1u) == 0u) {
            hc_down_inj_pair_hip(y_down, y_inj, x, w_down, sc_down, w_inj, sc_inj, rows, n_down, n_inj, k_cols, b);
        }
        return;
    }

    const uint8_t* wp = (is_inj ? w_inj : w_down) + static_cast<size_t>(row_w) * k_cols;
    float sc = is_inj ? sc_inj[row_w] : sc_down[row_w];

    if (rows == 1u) { hc_down_inj_row_block_hip<1u>(y_down, y_inj, x, wp, sc, is_inj, row_w, n_down, n_inj, k_cols); return; }
    if (rows == 2u) { hc_down_inj_row_block_hip<2u>(y_down, y_inj, x, wp, sc, is_inj, row_w, n_down, n_inj, k_cols); return; }
    if (rows == 3u) { hc_down_inj_row_block_hip<3u>(y_down, y_inj, x, wp, sc, is_inj, row_w, n_down, n_inj, k_cols); return; }
    if (rows == 4u) { hc_down_inj_row_block_hip<4u>(y_down, y_inj, x, wp, sc, is_inj, row_w, n_down, n_inj, k_cols); return; }
    // rows>=5 intentionally take the generic acc[8] path below: on gfx1200 the
    // <5>/<6>/<7>/<8> template instantiations measured 2-5x SLOWER than generic
    // (register-pressure cliff in accum_w; bench/rdna4/hc_down_bench.hip, see
    // docs/rdna4/benchmark-results.md). Revisit only with VGPR/spill evidence.

    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint32_t k16 = k_cols >> 4;
    for (uint32_t i = tid; i < k16; i += 256u) {
        uint4 wv = reinterpret_cast<const uint4*>(wp)[i];
        float4 f0 = decode_fp8x4(wv.x);
        float4 f1 = decode_fp8x4(wv.y);
        float4 f2 = decode_fp8x4(wv.z);
        float4 f3 = decode_fp8x4(wv.w);
        uint32_t x4_off = i << 2;
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            if (r < rows) {
                const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * k_cols) + x4_off;
                float4 x0 = xp[0u];
                float4 x1 = xp[1u];
                float4 x2 = xp[2u];
                float4 x3 = xp[3u];
                float s = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, fmaf(f0.z, x0.z, f0.w * x0.w)));
                s = fmaf(f1.x, x1.x, fmaf(f1.y, x1.y, fmaf(f1.z, x1.z, fmaf(f1.w, x1.w, s))));
                s = fmaf(f2.x, x2.x, fmaf(f2.y, x2.y, fmaf(f2.z, x2.z, fmaf(f2.w, x2.w, s))));
                s = fmaf(f3.x, x3.x, fmaf(f3.y, x3.y, fmaf(f3.z, x3.z, fmaf(f3.w, x3.w, s))));
                acc[r] += s;
            }
        }
    }

    __shared__ float s_red[8][8];
    #pragma unroll
    for (uint32_t r = 0u; r < 8u; ++r) {
        if (r < rows) {
            float ws = wave32_sum(acc[r]);
            if (lane == 0u) s_red[r][wid] = ws;
        }
    }
    __syncthreads();

    if (tid < rows) {
        float tot = s_red[tid][0] + s_red[tid][1] + s_red[tid][2] + s_red[tid][3]
                  + s_red[tid][4] + s_red[tid][5] + s_red[tid][6] + s_red[tid][7];
        if (is_inj) {
            y_inj[static_cast<size_t>(tid) * n_inj + row_w] = tot * sc;
        } else {
            y_down[static_cast<size_t>(tid) * n_down + row_w] = tot * sc;
        }
    }
}

// =================================================================================================
// RDNA 4 WMMA Hyper-Connections Up + Mix-Reduce (`rows = 2..16`, `hc_count == 4`, `hidden % 16 == 0`).
// 4 Wave32 warps = 4 streams concurrently, 16 output dims per block -> 128 blocks (2 blocks/CU!).
// Grid: (hidden / 16, 1, 1), Block: 128.
// =================================================================================================
extern "C" __global__ void smalltide_qwen4_hc_up_mix_reduce_fp8_wmma(
    float* __restrict__ x_mixed,
    _Float16* __restrict__ x16_out,
    const float* __restrict__ hc_down,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scales,
    const float* __restrict__ h_norm,
    uint32_t rows,
    uint32_t hc_count,
    uint32_t hidden
) {
    uint32_t tid = threadIdx.x;
    uint32_t s = tid >> 5;
    uint32_t l = tid & 31u;
    uint32_t d0 = blockIdx.x * 16u;
    if (d0 >= hidden) return;

    __shared__ __align__(16) _Float16 s_x[16][256];
    const float inv_c = 1.0f / static_cast<float>(hc_count);
    uint32_t total_x = rows * 256u;
    for (uint32_t idx = tid; idx < total_x; idx += 128u) {
        float v = hc_down[idx] * inv_c;
        s_x[idx >> 8][idx & 255u] = static_cast<_Float16>(v / (1.0f + expf(-v)));
    }
    __syncthreads();

    uint32_t dn = l & 15u;
    uint32_t d = d0 + dn;
    uint32_t am = l & 15u;
    bool a_ok = am < rows;
    uint32_t wrow = s * hidden + d;
    const uint8_t* wr = w_fp8 + static_cast<size_t>(wrow) * 256u;
    const _Float16* xr = s_x[a_ok ? am : 0u];
    uint32_t hoff = (l >> 4) * 16u;

    st_float8 acc = {};
    auto step32 = [&](uint32_t base, uint4 wv) {
        st_half8 a0 = {}, a1 = {};
        if (a_ok) {
            __builtin_memcpy(&a0, xr + base, sizeof(a0));
            __builtin_memcpy(&a1, xr + base + 8u, sizeof(a1));
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, fp8x8_to_half8(make_uint2(wv.x, wv.y)), acc);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, fp8x8_to_half8(make_uint2(wv.z, wv.w)), acc);
    };

    #pragma unroll
    for (uint32_t k = 0u; k < 256u; k += 64u) {
        uint32_t b0 = k + hoff;
        uint32_t b1 = k + 32u + hoff;
        uint4 w0 = *reinterpret_cast<const uint4*>(wr + b0);
        uint4 w1 = *reinterpret_cast<const uint4*>(wr + b1);
        step32(b0, w0);
        step32(b1, w1);
    }

    float sc_w = row_scales[wrow];
    __shared__ float s_mix[4][16][17];
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        uint32_t mm = (l >> 4) * 8u + i;
        if (mm < rows) {
            float hn = h_norm[(static_cast<size_t>(mm) * hc_count + s) * hidden + d];
            s_mix[s][mm][dn] = sigmoid_f32(acc[i] * sc_w) * hn;
        }
    }
    __syncthreads();

    uint32_t total_out = rows * 16u;
    for (uint32_t idx = tid; idx < total_out; idx += 128u) {
        uint32_t mm = idx >> 4;
        uint32_t col = idx & 15u;
        float sum = (s_mix[0][mm][col] + s_mix[1][mm][col])
                  + (s_mix[2][mm][col] + s_mix[3][mm][col]);
        float xm = sum * inv_c;
        size_t oidx = static_cast<size_t>(mm) * hidden + d0 + col;
        x_mixed[oidx] = xm;
        if (x16_out != nullptr) x16_out[oidx] = static_cast<_Float16>(xm);
    }
}

// =================================================================================================
// RDNA 4 WMMA Fused SwiGLU + FP8 GEMM (`rows = 2..16`, `k_cols <= 512`, `k_cols % 32 == 0`, `n_rows % 16 == 0`).
// Eliminates 40 `silu_mul` launches/step on Qwen4 `shared_down_proj` (`[2048, 512]`).
// Grid: (ceil(n_rows / 32), 1, 1), Block: 64 (2 Wave32 warps = 32 output rows/block).
// =================================================================================================
extern "C" __global__ void smalltide_gemv_fp8_swiglu_wmma(
    float* __restrict__ y,
    const float* __restrict__ gate,
    const float* __restrict__ up,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scales,
    uint32_t rows,
    uint32_t n_rows,
    uint32_t k_cols
) {
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t l = tid & 31u;

    __shared__ __align__(16) _Float16 s_x[16][512];
    uint32_t total_x = rows * k_cols;
    for (uint32_t idx = tid; idx < total_x; idx += 64u) {
        uint32_t r = idx / k_cols;
        uint32_t c = idx - r * k_cols;
        float g = gate[idx];
        float u = up[idx];
        s_x[r][c] = static_cast<_Float16>((g / (1.0f + expf(-g))) * u);
    }
    __syncthreads();

    uint32_t n0 = (blockIdx.x * 2u + warp) * 16u;
    uint32_t row = n0 + (l & 15u);
    bool b_ok = row < n_rows;
    uint32_t am = l & 15u;
    bool a_ok = am < rows;
    const _Float16* xr = s_x[a_ok ? am : 0u];
    const uint8_t* wr = w_fp8 + static_cast<size_t>(b_ok ? row : 0u) * k_cols;
    uint32_t hoff = (l >> 4) * 16u;

    st_float8 c = {};
    auto step32 = [&](uint32_t base, uint4 wv) {
        st_half8 a0 = {}, a1 = {};
        if (a_ok) {
            __builtin_memcpy(&a0, xr + base, sizeof(a0));
            __builtin_memcpy(&a1, xr + base + 8u, sizeof(a1));
        }
        c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, fp8x8_to_half8(make_uint2(wv.x, wv.y)), c);
        c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, fp8x8_to_half8(make_uint2(wv.z, wv.w)), c);
    };

    uint32_t k = 0u;
    for (; k + 64u <= k_cols; k += 64u) {
        uint32_t b0 = k + hoff;
        uint32_t b1 = k + 32u + hoff;
        uint4 w0 = b_ok ? *reinterpret_cast<const uint4*>(wr + b0) : make_uint4(0u, 0u, 0u, 0u);
        uint4 w1 = b_ok ? *reinterpret_cast<const uint4*>(wr + b1) : make_uint4(0u, 0u, 0u, 0u);
        step32(b0, w0);
        step32(b1, w1);
    }
    if (k < k_cols) {
        uint32_t b0 = k + hoff;
        uint4 w0 = b_ok ? *reinterpret_cast<const uint4*>(wr + b0) : make_uint4(0u, 0u, 0u, 0u);
        step32(b0, w0);
    }
    if (!b_ok) return;
    float sc = row_scales[row];
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        uint32_t mm = (l >> 4) * 8u + i;
        if (mm < rows) y[static_cast<size_t>(mm) * n_rows + row] = c[i] * sc;
    }
}

// =================================================================================================
// High-Impact Decode Launch Fusions (port of CUDA Pass-1/4 fusions):
//   (a) `smalltide_qwen4_hc_inject_moe_f32`: fuses `moe_post_rows` + `shared_gate_add` + `hc_inject` + `next_norm`
//   (b) `smalltide_qwen4_router_topk8_group_256`: fuses `router_softmax_topk8` + `x->x16` + 256-expert grouper
//   (c) `smalltide_vec_copy_batch_f32`: up to 48 float buffer copies in 1 launch
//   (d) `smalltide_qwen4_gdn_recurrent_rollback_batch_f32`: all 30 GDN rollback replays in 1 launch
// =================================================================================================

// Grid: (hc_count, rows, 1), Block: 256.
extern "C" __global__ void smalltide_qwen4_hc_inject_moe_f32(
    float* __restrict__ hyper,
    const float* __restrict__ moe_tmp,
    const uint32_t* __restrict__ slot_table,
    const uint32_t* __restrict__ route,
    const float* __restrict__ inj_raw,
    float* __restrict__ h_norm_out,
    const float* __restrict__ norm_w,
    const float* __restrict__ shared_out,
    const float* __restrict__ shared_gate,
    uint32_t rows,
    uint32_t hc_count,
    uint32_t hidden,
    float eps
) {
    uint32_t s = blockIdx.x;
    uint32_t r = blockIdx.y;
    if (r >= rows || s >= hc_count) return;

    uint32_t tid = threadIdx.x;
    uint32_t h4 = hidden >> 2;
    float inv_c = 1.0f / static_cast<float>(hc_count);
    float w = 2.0f * sigmoid_f32(inj_raw[static_cast<size_t>(r) * 16u + s] * inv_c);
    bool has_sh = (shared_out != nullptr);
    float sh_g = has_sh ? sigmoid_f32(shared_gate[static_cast<size_t>(r) * 16u]) : 0.0f;

    __shared__ float s_ew[8];
    if (tid == 0u) {
        const uint32_t* ids = route + static_cast<size_t>(r) * 16u;
        const float* wts = reinterpret_cast<const float*>(ids + 8u);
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
            s_ew[k] = ((ok_mask >> k) & 1u) ? (wts[k] * renorm) : 0.0f;
        }
    }
    __syncthreads();

    float ew0 = s_ew[0], ew1 = s_ew[1], ew2 = s_ew[2], ew3 = s_ew[3];
    float ew4 = s_ew[4], ew5 = s_ew[5], ew6 = s_ew[6], ew7 = s_ew[7];

    const float4* mp = reinterpret_cast<const float4*>(moe_tmp + static_cast<size_t>(r) * 8u * hidden);
    const float4* sp = has_sh ? reinterpret_cast<const float4*>(shared_out + static_cast<size_t>(r) * hidden) : nullptr;
    float4* hp = reinterpret_cast<float4*>(hyper + (static_cast<size_t>(r) * hc_count + s) * hidden);

    auto load_routed4 = [&](uint32_t i) -> float4 {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        auto add_k = [&](uint32_t k, float wk) {
            if (wk != 0.0f) {
                float4 v = mp[static_cast<size_t>(k) * h4 + i];
                acc.x = fmaf(wk, v.x, acc.x);
                acc.y = fmaf(wk, v.y, acc.y);
                acc.z = fmaf(wk, v.z, acc.z);
                acc.w = fmaf(wk, v.w, acc.w);
            }
        };
        add_k(0u, ew0); add_k(1u, ew1); add_k(2u, ew2); add_k(3u, ew3);
        add_k(4u, ew4); add_k(5u, ew5); add_k(6u, ew6); add_k(7u, ew7);
        return acc;
    };

    if (h_norm_out == nullptr) {
        for (uint32_t i = tid; i < h4; i += 256u) {
            float4 yv = load_routed4(i);
            if (has_sh) {
                float4 sv = sp[i];
                yv.x = fmaf(sh_g, sv.x, yv.x);
                yv.y = fmaf(sh_g, sv.y, yv.y);
                yv.z = fmaf(sh_g, sv.z, yv.z);
                yv.w = fmaf(sh_g, sv.w, yv.w);
            }
            float4 hv = hp[i];
            hp[i] = make_float4(
                fmaf(w, yv.x, hv.x),
                fmaf(w, yv.y, hv.y),
                fmaf(w, yv.z, hv.z),
                fmaf(w, yv.w, hv.w)
            );
        }
        return;
    }

    float sq = 0.0f;
    float4 r0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 r1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (h4 == 512u) {
        float4 y0 = load_routed4(tid);
        float4 y1 = load_routed4(tid + 256u);
        float4 h0 = hp[tid], h1 = hp[tid + 256u];
        if (has_sh) {
            float4 s0 = sp[tid], s1 = sp[tid + 256u];
            y0.x = fmaf(sh_g, s0.x, y0.x); y0.y = fmaf(sh_g, s0.y, y0.y);
            y0.z = fmaf(sh_g, s0.z, y0.z); y0.w = fmaf(sh_g, s0.w, y0.w);
            y1.x = fmaf(sh_g, s1.x, y1.x); y1.y = fmaf(sh_g, s1.y, y1.y);
            y1.z = fmaf(sh_g, s1.z, y1.z); y1.w = fmaf(sh_g, s1.w, y1.w);
        }
        r0 = make_float4(fmaf(w, y0.x, h0.x), fmaf(w, y0.y, h0.y), fmaf(w, y0.z, h0.z), fmaf(w, y0.w, h0.w));
        hp[tid] = r0;
        r1 = make_float4(fmaf(w, y1.x, h1.x), fmaf(w, y1.y, h1.y), fmaf(w, y1.z, h1.z), fmaf(w, y1.w, h1.w));
        hp[tid + 256u] = r1;
        sq = fmaf(r0.x, r0.x, fmaf(r0.y, r0.y, fmaf(r0.z, r0.z, r0.w * r0.w)));
        sq = fmaf(r1.x, r1.x, fmaf(r1.y, r1.y, fmaf(r1.z, r1.z, fmaf(r1.w, r1.w, sq))));
    } else {
        for (uint32_t i = tid; i < h4; i += 256u) {
            float4 yv = load_routed4(i);
            float4 hv = hp[i];
            if (has_sh) {
                float4 sv = sp[i];
                yv.x = fmaf(sh_g, sv.x, yv.x);
                yv.y = fmaf(sh_g, sv.y, yv.y);
                yv.z = fmaf(sh_g, sv.z, yv.z);
                yv.w = fmaf(sh_g, sv.w, yv.w);
            }
            float4 nv = make_float4(fmaf(w, yv.x, hv.x), fmaf(w, yv.y, hv.y), fmaf(w, yv.z, hv.z), fmaf(w, yv.w, hv.w));
            hp[i] = nv;
            sq = fmaf(nv.x, nv.x, fmaf(nv.y, nv.y, fmaf(nv.z, nv.z, fmaf(nv.w, nv.w, sq))));
        }
    }

    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    __shared__ float s_warp[8];
    __shared__ float s_inv;
    sq = wave32_sum(sq);
    if (lane == 0u) s_warp[wid] = sq;
    __syncthreads();
    if (wid == 0u) {
        float v = (lane < 8u) ? s_warp[lane] : 0.0f;
        float tot = wave32_sum(v);
        if (lane == 0u) s_inv = rsqrtf(tot / static_cast<float>(hidden) + eps);
    }
    __syncthreads();
    float inv = s_inv;

    const float4* wp = reinterpret_cast<const float4*>(norm_w + static_cast<size_t>(s) * hidden);
    float4* op = reinterpret_cast<float4*>(h_norm_out + (static_cast<size_t>(r) * hc_count + s) * hidden);
    if (h4 == 512u) {
        float4 w0 = wp[tid];
        op[tid] = make_float4(r0.x * inv * (1.0f + w0.x), r0.y * inv * (1.0f + w0.y), r0.z * inv * (1.0f + w0.z), r0.w * inv * (1.0f + w0.w));
        float4 w1 = wp[tid + 256u];
        op[tid + 256u] = make_float4(r1.x * inv * (1.0f + w1.x), r1.y * inv * (1.0f + w1.y), r1.z * inv * (1.0f + w1.z), r1.w * inv * (1.0f + w1.w));
    } else {
        for (uint32_t i = tid; i < h4; i += 256u) {
            float4 hv = hp[i], wv = wp[i];
            op[i] = make_float4(hv.x * inv * (1.0f + wv.x), hv.y * inv * (1.0f + wv.y), hv.z * inv * (1.0f + wv.z), hv.w * inv * (1.0f + wv.w));
        }
    }
}

// Fused 256-expert softmax+top8 router + `x -> x16` + grouped MoE work/pairs builder (`rows <= 16`).
// Grid: (1, 1, 1), Block: 256.
extern "C" __global__ void smalltide_qwen4_router_topk8_group_256(
    uint32_t* __restrict__ work,
    uint32_t* __restrict__ pairs,
    uint32_t* __restrict__ route,
    const float* __restrict__ router_logits,
    const uint32_t* __restrict__ slot_table,
    uint32_t num_experts,
    uint32_t rows,
    uint32_t norm_topk_prob,
    _Float16* __restrict__ x16,
    const float* __restrict__ x,
    uint32_t n_x
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wid = tid >> 5;

    if (n_x > 0u) {
        for (uint32_t i = tid; i < n_x; i += 256u) {
            x16[i] = static_cast<_Float16>(x[i]);
        }
    }

    __shared__ uint16_t s_pe[512];
    __shared__ uint32_t s_mask_lo[256], s_mask_hi[256];
    __shared__ uint32_t s_wsum[8], s_osum[8];
    __shared__ uint32_t s_tot_nw;

    const uint32_t np_total = rows * 8u;
    if (np_total <= 64u) {
        s_mask_lo[tid] = 0u;
        s_mask_hi[tid] = 0u;
    }
    __syncthreads();

    for (uint32_t r = wid; r < rows; r += 8u) {
        const float* rl = router_logits + static_cast<size_t>(r) * num_experts;
        float vals[8];
        float rmax = -1e30f;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            uint32_t e = j * 32u + lane;
            float v = (e < num_experts) ? rl[e] : -1e30f;
            vals[j] = v;
            rmax = fmaxf(rmax, v);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor(rmax, off, 32));

        float psum = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            uint32_t e = j * 32u + lane;
            float ev = (e < num_experts) ? expf(vals[j] - rmax) : 0.0f;
            vals[j] = ev;
            psum += ev;
        }
        float inv_s = wave32_sum(psum);
        inv_s = (inv_s > 0.0f) ? (1.0f / inv_s) : 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            uint32_t e = j * 32u + lane;
            float v = (e < num_experts) ? (vals[j] * inv_s) : -1.0f;
            // NaN-safe (#18): a NaN row would leave `bi = 0xFFFFFFFF`, and that id indexes the
            // slot table / expert pool out of bounds (a page fault, surfacing as hipError_t=719).
            // Map non-finite weights to 0 so a bad row still routes to valid ids with weight 0.
            vals[j] = (e < num_experts && !(v >= 0.0f)) ? 0.0f : v;
        }

        uint32_t top_i[8];
        float top_w[8];
        float w_tot = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            float bv = -2.0f;
            uint32_t bi = 0xFFFFFFFFu;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                uint32_t e = j * 32u + lane;
                float v = vals[j];
                if (v > bv || (v == bv && e < bi)) {
                    bv = v;
                    bi = e;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor(bv, off, 32);
                uint32_t oi = __shfl_xor(bi, off, 32);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            top_i[k] = bi;
            top_w[k] = bv;
            w_tot += bv;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                if (j * 32u + lane == bi) vals[j] = -3.0f;  // below the -2 start: never re-picked
            }
        }
        if (lane < 8u) {
            uint32_t id = top_i[lane];
            float w = top_w[lane];
            if (norm_topk_prob != 0u && w_tot > 1e-12f) w /= w_tot;
            uint32_t* dst = route + static_cast<size_t>(r) * 16u;
            dst[lane] = id;
            reinterpret_cast<float*>(dst + 8u)[lane] = w;
            uint32_t q = r * 8u + lane;
            if (np_total <= 64u) {
                if (q < 32u) atomicOr(&s_mask_lo[id], 1u << q);
                else         atomicOr(&s_mask_hi[id], 1u << (q - 32u));
            } else {
                s_pe[q] = static_cast<uint16_t>(id);
            }
        }
    }
    __syncthreads();

    uint32_t slot = slot_table[tid];
    uint32_t cnt = 0u, nw = 0u;
    uint64_t hit_mask = 0ull;
    if (slot != 0xFFFFFFFFu) {
        if (np_total <= 64u) {
            hit_mask = static_cast<uint64_t>(s_mask_lo[tid]) | (static_cast<uint64_t>(s_mask_hi[tid]) << 32);
            cnt = static_cast<uint32_t>(__popcll(hit_mask));
        } else {
            for (uint32_t q = 0u; q < np_total; ++q) {
                if (s_pe[q] == tid) ++cnt;
            }
        }
        nw = (cnt + 15u) >> 4;
    }

    uint32_t w_inc = nw, o_inc = cnt;
    #pragma unroll
    for (uint32_t d = 1u; d < 32u; d <<= 1u) {
        uint32_t w_up = __shfl_up(w_inc, d, 32);
        uint32_t o_up = __shfl_up(o_inc, d, 32);
        if (lane >= d) { w_inc += w_up; o_inc += o_up; }
    }
    if (lane == 31u) { s_wsum[wid] = w_inc; s_osum[wid] = o_inc; }
    uint32_t wi0 = w_inc - nw;
    uint32_t off = o_inc - cnt;
    __syncthreads();

    if (tid == 0u) {
        uint32_t wt = 0u, ot = 0u;
        for (uint32_t w = 0u; w < 8u; ++w) {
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
    if (cnt > 0u) {
        uint32_t dst = off;
        if (np_total <= 64u) {
            uint64_t m = hit_mask;
            while (m != 0ull) {
                uint32_t q = static_cast<uint32_t>(__ffsll(static_cast<long long>(m)) - 1);
                pairs[dst++] = q;
                m &= m - 1ull;
            }
        } else {
            for (uint32_t q = 0u; q < np_total; ++q) {
                if (s_pe[q] == tid) pairs[dst++] = q;
            }
        }
        for (uint32_t p = 0u; p < cnt; p += 16u) {
            uint32_t k = wi0 + (p >> 4);
            work[k * 4u + 0u] = slot;
            work[k * 4u + 1u] = off + p;
            work[k * 4u + 2u] = min(16u, cnt - p);
            work[k * 4u + 3u] = 0u;
        }
    }
    uint32_t max_w = (rows <= 16u) ? np_total : 256u;
    uint32_t tot_nw = s_tot_nw;
    for (uint32_t k = tot_nw + tid; k < max_w; k += 256u) {
        work[k * 4u + 0u] = 0u;
        work[k * 4u + 1u] = 0u;
        work[k * 4u + 2u] = 0u;
        work[k * 4u + 3u] = 0u;
    }
}

struct BatchCopyItem {
    float* dst;
    const float* src;
    uint32_t n;
    uint32_t _pad;
};
struct BatchCopyArgs {
    BatchCopyItem items[48];
    uint32_t count;
};

// Grid: (count, 1, 1), Block: 256. Copies up to 48 float buffers in 1 single kernel launch!
extern "C" __global__ void smalltide_vec_copy_batch_f32(BatchCopyArgs a) {
    uint32_t idx = blockIdx.x;
    if (idx >= a.count) return;
    const BatchCopyItem it = a.items[idx];
    uint32_t n4 = it.n >> 2;
    float4* dst4 = reinterpret_cast<float4*>(it.dst);
    const float4* src4 = reinterpret_cast<const float4*>(it.src);
    for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
        dst4[i] = src4[i];
    }
    uint32_t tail = n4 << 2;
    for (uint32_t i = tail + threadIdx.x; i < it.n; i += blockDim.x) {
        it.dst[i] = it.src[i];
    }
}

struct GdnRollbackArgs {
    float* ssm[32];
    const float* qkv[32];
    const float* beta[32];
    const float* g[32];
    uint32_t n_layers;
};

// Batched GDN recurrent rollback across all 30 layers in ONE launch!
// Grid: (num_v_heads=32, 8, n_layers=30), Block: 128.
extern "C" __global__ void smalltide_qwen4_gdn_recurrent_rollback_batch_f32(
    GdnRollbackArgs a,
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    uint32_t rows
) {
    uint32_t hv = blockIdx.x;
    uint32_t v_blk = blockIdx.y;
    uint32_t li = blockIdx.z;
    if (hv >= num_v_heads || li >= a.n_layers) return;

    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t v0 = v_blk * 16u + warp * 4u;
    uint32_t hk = hv / (num_v_heads / num_k_heads);

    const uint32_t key_dim = num_k_heads * 128u;
    const uint32_t val_dim = num_v_heads * 128u;
    const uint32_t qkv_stride = 2u * key_dim + val_dim;

    float* state = a.ssm[li];
    const float* qkv_conv = a.qkv[li];
    const float* beta = a.beta[li];
    const float* g = a.g[li];

    size_t s_head_base = static_cast<size_t>(hv) * 128u * 32u;
    float4* s4 = reinterpret_cast<float4*>(state) + s_head_base;
    float4 s0 = s4[static_cast<size_t>(v0 + 0u) * 32u + lane];
    float4 s1 = s4[static_cast<size_t>(v0 + 1u) * 32u + lane];
    float4 s2 = s4[static_cast<size_t>(v0 + 2u) * 32u + lane];
    float4 s3 = s4[static_cast<size_t>(v0 + 3u) * 32u + lane];

    for (uint32_t t = 0u; t < rows; ++t) {
        const float* row_ptr = qkv_conv + static_cast<size_t>(t) * qkv_stride;
        float4 kv = reinterpret_cast<const float4*>(row_ptr + key_dim + static_cast<size_t>(hk) * 128u)[lane];
        float ksq = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w)));
        float k_inv = rsqrtf(wave32_sum(ksq) + 1e-6f);
        kv.x *= k_inv; kv.y *= k_inv; kv.z *= k_inv; kv.w *= k_inv;

        float decay = expf(g[static_cast<size_t>(t) * num_v_heads + hv]);
        float bt = beta[static_cast<size_t>(t) * num_v_heads + hv];
        float4 vv = *reinterpret_cast<const float4*>(row_ptr + 2u * key_dim + static_cast<size_t>(hv) * 128u + v0);

        s0.x *= decay; s0.y *= decay; s0.z *= decay; s0.w *= decay;
        s1.x *= decay; s1.y *= decay; s1.z *= decay; s1.w *= decay;
        s2.x *= decay; s2.y *= decay; s2.z *= decay; s2.w *= decay;
        s3.x *= decay; s3.y *= decay; s3.z *= decay; s3.w *= decay;

        float m0 = wave32_sum(fmaf(s0.x, kv.x, fmaf(s0.y, kv.y, fmaf(s0.z, kv.z, s0.w * kv.w))));
        float m1 = wave32_sum(fmaf(s1.x, kv.x, fmaf(s1.y, kv.y, fmaf(s1.z, kv.z, s1.w * kv.w))));
        float m2 = wave32_sum(fmaf(s2.x, kv.x, fmaf(s2.y, kv.y, fmaf(s2.z, kv.z, s2.w * kv.w))));
        float m3 = wave32_sum(fmaf(s3.x, kv.x, fmaf(s3.y, kv.y, fmaf(s3.z, kv.z, s3.w * kv.w))));

        float d0 = (vv.x - m0) * bt;
        float d1 = (vv.y - m1) * bt;
        float d2 = (vv.z - m2) * bt;
        float d3 = (vv.w - m3) * bt;

        s0.x = fmaf(kv.x, d0, s0.x); s0.y = fmaf(kv.y, d0, s0.y); s0.z = fmaf(kv.z, d0, s0.z); s0.w = fmaf(kv.w, d0, s0.w);
        s1.x = fmaf(kv.x, d1, s1.x); s1.y = fmaf(kv.y, d1, s1.y); s1.z = fmaf(kv.z, d1, s1.z); s1.w = fmaf(kv.w, d1, s1.w);
        s2.x = fmaf(kv.x, d2, s2.x); s2.y = fmaf(kv.y, d2, s2.y); s2.z = fmaf(kv.z, d2, s2.z); s2.w = fmaf(kv.w, d2, s2.w);
        s3.x = fmaf(kv.x, d3, s3.x); s3.y = fmaf(kv.y, d3, s3.y); s3.z = fmaf(kv.z, d3, s3.z); s3.w = fmaf(kv.w, d3, s3.w);
    }

    s4[static_cast<size_t>(v0 + 0u) * 32u + lane] = s0;
    s4[static_cast<size_t>(v0 + 1u) * 32u + lane] = s1;
    s4[static_cast<size_t>(v0 + 2u) * 32u + lane] = s2;
    s4[static_cast<size_t>(v0 + 3u) * 32u + lane] = s3;
}

// =================================================================================================
// Fused FP8 LM-head chunked greedy argmax: computes FP8 logits on the fly per vocab chunk and
// tracks the running max in registers (no [rows, vocab] logits buffer materialized in VRAM).
// Grid: (n_chunks, 1), Block: 128 (4 Wave32 warps, each owns chunk_cols/4 vocab rows).
// Contract: 1 <= rows <= 8, k_cols <= 4096, k_cols % 16 == 0, chunk_cols >= 4, chunk_cols % 4 == 0.
// =================================================================================================
// Interleaved vocab-row loop for the LM-head argmax: V vocab rows per warp
// iteration share one load of x (reused V times). Measured on gfx1200
// (bench/rdna4/lmhead_variants.hip): V=2 gives ~296 GB/s effective weight
// bandwidth at rows<=4 vs ~186 GB/s for the serial loop; V=4 wins at rows>=5.
// Per-row FMA accumulation order is unchanged from the serial kernel.
// Weight chunks are loaded inside the chunk loop (one uint4 per vocab row at a
// time) so the kernel stays correct for k_cols up to 4096 (8 chunks/lane)
// without holding V*8 uint4 in registers.
template <uint32_t V>
__device__ __forceinline__ void lmhead_argmax_rows_impl(
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scales,
    uint32_t rows,
    uint32_t k_cols,
    uint32_t v_base,
    uint32_t v_end,
    uint32_t lane,
    float* best_val,
    uint32_t* best_idx
) {
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const uint32_t k16 = k_cols >> 4;
    uint32_t v = v_base;
    for (; v + V <= v_end; v += V) {
        const uint4* w4[V];
        float scw[V];
        #pragma unroll
        for (uint32_t s = 0u; s < V; ++s) {
            w4[s] = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(v + s) * k_cols);
            scw[s] = row_scales[v + s];
        }
        for (uint32_t r = 0u; r < rows; ++r) {
            const float4* xr = x4 + static_cast<size_t>(r) * (k_cols >> 2);
            float acc[V][4];
            #pragma unroll
            for (uint32_t s = 0u; s < V; ++s)
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) acc[s][j] = 0.0f;
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                uint32_t c = lane + i * 32u;
                if (c >= k16) break;
                uint32_t base4 = c << 2;
                float4 xv0 = xr[base4 + 0], xv1 = xr[base4 + 1], xv2 = xr[base4 + 2], xv3 = xr[base4 + 3];
                #pragma unroll
                for (uint32_t s = 0u; s < V; ++s) {
                    uint4 w = w4[s][c];
                    float4 f0 = decode_fp8x4(w.x), f1 = decode_fp8x4(w.y);
                    float4 f2 = decode_fp8x4(w.z), f3 = decode_fp8x4(w.w);
                    acc[s][0] = fmaf(f0.x, xv0.x, acc[s][0]); acc[s][0] = fmaf(f0.y, xv0.y, acc[s][0]); acc[s][0] = fmaf(f0.z, xv0.z, acc[s][0]); acc[s][0] = fmaf(f0.w, xv0.w, acc[s][0]);
                    acc[s][1] = fmaf(f1.x, xv1.x, acc[s][1]); acc[s][1] = fmaf(f1.y, xv1.y, acc[s][1]); acc[s][1] = fmaf(f1.z, xv1.z, acc[s][1]); acc[s][1] = fmaf(f1.w, xv1.w, acc[s][1]);
                    acc[s][2] = fmaf(f2.x, xv2.x, acc[s][2]); acc[s][2] = fmaf(f2.y, xv2.y, acc[s][2]); acc[s][2] = fmaf(f2.z, xv2.z, acc[s][2]); acc[s][2] = fmaf(f2.w, xv2.w, acc[s][2]);
                    acc[s][3] = fmaf(f3.x, xv3.x, acc[s][3]); acc[s][3] = fmaf(f3.y, xv3.y, acc[s][3]); acc[s][3] = fmaf(f3.z, xv3.z, acc[s][3]); acc[s][3] = fmaf(f3.w, xv3.w, acc[s][3]);
                }
            }
            #pragma unroll
            for (uint32_t s = 0u; s < V; ++s) {
                float logit = wave32_sum((acc[s][0] + acc[s][1]) + (acc[s][2] + acc[s][3])) * scw[s];
                if (lane == 0u && logit > best_val[r]) { best_val[r] = logit; best_idx[r] = v + s; }
            }
        }
    }
    for (; v < v_end; ++v) {
        const uint4* w4 = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(v) * k_cols);
        float sc_w = row_scales[v];
        for (uint32_t r = 0u; r < rows; ++r) {
            const float4* xr = x4 + static_cast<size_t>(r) * (k_cols >> 2);
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                uint32_t c = lane + i * 32u;
                if (c >= k16) break;
                uint32_t base4 = c << 2;
                float4 xv0 = xr[base4 + 0], xv1 = xr[base4 + 1], xv2 = xr[base4 + 2], xv3 = xr[base4 + 3];
                uint4 w = w4[c];
                float4 f0 = decode_fp8x4(w.x), f1 = decode_fp8x4(w.y);
                float4 f2 = decode_fp8x4(w.z), f3 = decode_fp8x4(w.w);
                a0 = fmaf(f0.x, xv0.x, a0); a0 = fmaf(f0.y, xv0.y, a0); a0 = fmaf(f0.z, xv0.z, a0); a0 = fmaf(f0.w, xv0.w, a0);
                a1 = fmaf(f1.x, xv1.x, a1); a1 = fmaf(f1.y, xv1.y, a1); a1 = fmaf(f1.z, xv1.z, a1); a1 = fmaf(f1.w, xv1.w, a1);
                a2 = fmaf(f2.x, xv2.x, a2); a2 = fmaf(f2.y, xv2.y, a2); a2 = fmaf(f2.z, xv2.z, a2); a2 = fmaf(f2.w, xv2.w, a2);
                a3 = fmaf(f3.x, xv3.x, a3); a3 = fmaf(f3.y, xv3.y, a3); a3 = fmaf(f3.z, xv3.z, a3); a3 = fmaf(f3.w, xv3.w, a3);
            }
            float logit = wave32_sum((a0 + a1) + (a2 + a3)) * sc_w;
            if (lane == 0u && logit > best_val[r]) { best_val[r] = logit; best_idx[r] = v; }
        }
    }
}

extern "C" __global__ void smalltide_qwen4_lmhead_argmax_f32(
    float* __restrict__ part_val,
    uint32_t* __restrict__ part_idx,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scales,
    uint32_t rows,
    uint32_t vocab,
    uint32_t k_cols,
    uint32_t chunk_cols
) {
    if (rows == 0u || rows > 8u || k_cols == 0u || k_cols > 4096u || (k_cols & 15u) != 0u ||
        chunk_cols < 4u || (chunk_cols & 3u) != 0u) {
        return;
    }
    uint32_t chunk = blockIdx.x;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t per_warp = chunk_cols >> 2;
    uint32_t v_base = chunk * chunk_cols + warp * per_warp;
    uint32_t v_end = min(v_base + per_warp, vocab);
    uint32_t n_chunks = (vocab + chunk_cols - 1u) / chunk_cols;

    float best_val[8];
    uint32_t best_idx[8];
    #pragma unroll
    for (uint32_t r = 0u; r < 8u; ++r) {
        best_val[r] = -3.4028235e38f;
        best_idx[r] = 0u;
    }
    if (rows <= 4u) {
        lmhead_argmax_rows_impl<2u>(x, w_fp8, row_scales, rows, k_cols, v_base, v_end, lane, best_val, best_idx);
    } else if (k_cols <= 2048u) {
        lmhead_argmax_rows_impl<4u>(x, w_fp8, row_scales, rows, k_cols, v_base, v_end, lane, best_val, best_idx);
    } else {
        lmhead_argmax_rows_impl<2u>(x, w_fp8, row_scales, rows, k_cols, v_base, v_end, lane, best_val, best_idx);
    }

    __shared__ float s_val[8][4];
    __shared__ uint32_t s_idx[8][4];
    if (lane == 0u) {
        for (uint32_t r = 0u; r < rows; ++r) {
            s_val[r][warp] = best_val[r];
            s_idx[r][warp] = best_idx[r];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        for (uint32_t r = 0u; r < rows; ++r) {
            float bv = s_val[r][0];
            uint32_t bi = s_idx[r][0];
            for (uint32_t w = 1u; w < 4u; ++w) {
                if (s_val[r][w] > bv) {
                    bv = s_val[r][w];
                    bi = s_idx[r][w];
                }
            }
            part_val[static_cast<size_t>(r) * n_chunks + chunk] = bv;
            part_idx[static_cast<size_t>(r) * n_chunks + chunk] = bi;
        }
    }
}

// Final reduction of chunked partials: one Wave32 per row, writing winning token id + value.
extern "C" __global__ void smalltide_qwen4_argmax_reduce_f32(
    uint32_t* __restrict__ out_token,
    float* __restrict__ out_val,
    const float* __restrict__ part_val,
    const uint32_t* __restrict__ part_idx,
    uint32_t rows,
    uint32_t n_chunks
) {
    uint32_t row = blockIdx.x;
    if (row >= rows) return;
    uint32_t lane = threadIdx.x & 31u;
    float best = -3.4028235e38f;
    uint32_t best_idx = 0u;
    const float* pv = part_val + static_cast<size_t>(row) * n_chunks;
    const uint32_t* pi = part_idx + static_cast<size_t>(row) * n_chunks;
    for (uint32_t c = lane; c < n_chunks; c += 32u) {
        float v = pv[c];
        if (v > best) {
            best = v;
            best_idx = pi[c];
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down(best, off, 32);
        uint32_t oi = __shfl_down(best_idx, off, 32);
        if (ov > best) {
            best = ov;
            best_idx = oi;
        }
    }
    if (lane == 0u) {
        out_token[row] = best_idx;
        if (out_val != nullptr) out_val[row] = best;
    }
}

// =================================================================================================
// Mapped coherent ring publish kernels: GPU-producer side of zero-copy route / final-token transport.
// Layout matches pager.rs MAPPED_* constants:
//   layer slot stride 512 B (ids u16[64] @0, weights f32[64] @128, ready_seq u64 @448);
//   final slot 128 B (token_ids u32[8] @0, max_logits f32[8] @32, ready_seq u64 @64).
// =================================================================================================
extern "C" __global__ void smalltide_qwen4_route_publish_f32(
    uint8_t* __restrict__ mapped_step,
    const uint32_t* __restrict__ route,
    uint32_t layer,
    uint32_t rows,
    uint64_t seq
) {
    if (threadIdx.x != 0u || blockIdx.x != 0u || rows > 8u) return;
    uint8_t* slot = mapped_step + static_cast<size_t>(layer) * 512u;
    uint16_t* ids = reinterpret_cast<uint16_t*>(slot);
    float* wts = reinterpret_cast<float*>(slot + 128u);
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t k = 0u; k < 8u; ++k) {
            ids[r * 8u + k] = static_cast<uint16_t>(route[r * 16u + k]);
            wts[r * 8u + k] = __uint_as_float(route[r * 16u + 8u + k]);
        }
    }
    __threadfence_system();
    *reinterpret_cast<volatile uint64_t*>(slot + 448u) = seq;
    __threadfence_system();
}

extern "C" __global__ void smalltide_qwen4_token_publish_f32(
    uint8_t* __restrict__ mapped_final,
    const uint32_t* __restrict__ argmax_ids,
    const float* __restrict__ argmax_vals,
    uint32_t rows,
    uint64_t seq
) {
    if (threadIdx.x != 0u || blockIdx.x != 0u || rows > 8u) return;
    uint32_t* tids = reinterpret_cast<uint32_t*>(mapped_final);
    float* tvals = reinterpret_cast<float*>(mapped_final + 32u);
    for (uint32_t r = 0u; r < rows; ++r) {
        tids[r] = argmax_ids[r];
        tvals[r] = (argmax_vals != nullptr) ? argmax_vals[r] : 0.0f;
    }
    __threadfence_system();
    *reinterpret_cast<volatile uint64_t*>(mapped_final + 64u) = seq;
    __threadfence_system();
}

// =================================================================================================
// Device-side Mapped Doorbell Ring for Graph-Captured CPU-Overlapped MoE Misses (ROCm HIP).
// Identical 64 B header + 545,344 B/layer coherent mapped layout as CUDA qwen4_ops.cuh.
// =================================================================================================
extern "C" __global__ void smalltide_qwen4_doorbell_publish_f32(
    uint8_t* __restrict__ mapped_ring,
    const uint32_t* __restrict__ route,
    const uint32_t* __restrict__ slot_table,
    const float* __restrict__ x_mixed,
    uint32_t layer,
    uint32_t rows,
    uint32_t hidden,
    uint64_t step_seq,
    uint32_t* __restrict__ d_mc_vram
) {
    if (rows == 0u || rows > 8u || hidden > 2048u) return;
    uint32_t tid = threadIdx.x;
    uint8_t* slot = mapped_ring + 64ull + static_cast<size_t>(layer) * 545344ull;
    uint32_t np = rows * 8u;

    __shared__ uint32_t s_miss_cnt;
    __shared__ uint32_t s_n_act;
    __shared__ uint8_t s_act_rows[8];
    __shared__ uint8_t s_is_miss[64];
    __shared__ uint16_t s_miss_pairs[64];
    __shared__ uint64_t s_seq;

    if (tid < np) {
        uint32_t r = tid >> 3;
        uint32_t k = tid & 7u;
        uint32_t e = route[r * 16u + k];
        float wt = __uint_as_float(route[r * 16u + 8u + k]);
        reinterpret_cast<uint16_t*>(slot + 64u)[tid] = static_cast<uint16_t>(e);
        reinterpret_cast<float*>(slot + 192u)[tid] = wt;
        s_is_miss[tid] = (e < 256u && slot_table[e] == 0xFFFFFFFFu) ? 1u : 0u;
    } else if (tid == 64u) {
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
                rmask |= (1u << (idx >> 3));
            }
        }
        uint32_t n_act = 0u;
        for (uint32_t r = 0u; r < rows; ++r) {
            if (rmask & (1u << r)) {
                s_act_rows[n_act++] = static_cast<uint8_t>(r);
            }
        }
        __hip_atomic_store(reinterpret_cast<uint32_t*>(slot + 16u), mc, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(reinterpret_cast<uint32_t*>(slot + 20u), rows, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        // Mirror miss_count into VRAM (same `desc+4092` word the fused router path uses)
        // so `doorbell_wait_scatter` can exit on zero-miss layers with ZERO PCIe reads,
        // also on the unfused/single-row path. Written unconditionally every layer/step.
        if (d_mc_vram != nullptr) *d_mc_vram = mc;
        s_miss_cnt = mc;
        s_n_act = n_act;
    }
    __syncthreads();

    uint32_t mc = s_miss_cnt;
    if (mc > 0u) {
        if (tid < mc) {
            reinterpret_cast<uint16_t*>(slot + 448u)[tid] = s_miss_pairs[tid];
        }
        uint32_t n_act = s_n_act;
        uint32_t n_blk_row = hidden >> 4;
        uint32_t total_blks = n_act * n_blk_row;
        int8_t* q8_dst = reinterpret_cast<int8_t*>(slot + 576u);
        float* sc_dst = reinterpret_cast<float*>(slot + 16960u);
        for (uint32_t idx = tid; idx < total_blks; idx += blockDim.x) {
            uint32_t ar = idx / n_blk_row;
            uint32_t lb = idx - ar * n_blk_row;
            uint32_t r = static_cast<uint32_t>(s_act_rows[ar]);
            uint32_t b = r * n_blk_row + lb;
            const float4* x4 = reinterpret_cast<const float4*>(x_mixed + static_cast<size_t>(b) * 16u);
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
// Fuses 256-expert `router_softmax_topk8` + `doorbell_publish` + `moe_group_rows_256` + `x->x16`
// into ONE launch for `rows <= 8` (1:1 with CUDA qwen4_ops.cuh).
extern "C" __global__ void smalltide_qwen4_router_doorbell_group_256(
    uint32_t* __restrict__ work,
    uint32_t* __restrict__ pairs,
    uint32_t* __restrict__ route,
    const float* __restrict__ router_logits,
    const uint32_t* __restrict__ slot_table,
    _Float16* __restrict__ x16,
    const float* __restrict__ x,
    uint8_t* __restrict__ mapped_ring,
    uint32_t num_experts,
    uint32_t rows,
    uint32_t hidden,
    uint32_t norm_topk_prob,
    uint32_t layer,
    uint64_t step_seq
) {
    if (rows == 0u || rows > 8u || hidden > 2048u) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wid = tid >> 5;
    const uint32_t np_total = rows * 8u;
    uint8_t* slot_ring = mapped_ring + 64ull + static_cast<size_t>(layer) * 545344ull;

    uint32_t slot = (tid < num_experts) ? slot_table[tid] : 0xFFFFFFFFu;
    const bool do_norm = (norm_topk_prob & 1u) != 0u;
    const bool skip_x16 = (norm_topk_prob & 2u) != 0u;

    __shared__ uint16_t s_pe[64];
    __shared__ float s_pw[64];
    __shared__ uint8_t s_is_miss[64];
    __shared__ uint16_t s_miss_pairs[64];
    __shared__ uint8_t s_act_rows[8];
    __shared__ uint32_t s_mask_lo[256], s_mask_hi[256];
    __shared__ uint32_t s_wsum[8], s_osum[8];
    __shared__ uint32_t s_tot_nw;
    __shared__ uint32_t s_miss_cnt;
    __shared__ uint32_t s_n_act;
    __shared__ uint64_t s_seq;

    s_mask_lo[tid] = 0u;
    s_mask_hi[tid] = 0u;
    __syncthreads();

    if (wid < rows) {
        const uint32_t r = wid;
        const float* rl = router_logits + static_cast<size_t>(r) * num_experts;
        float vals[8];
        float rmax = -1e30f;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            uint32_t e = j * 32u + lane;
            float v = (e < num_experts) ? rl[e] : -1e30f;
            vals[j] = v;
            rmax = fmaxf(rmax, v);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor(rmax, off, 32));

        float psum = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            uint32_t e = j * 32u + lane;
            float ev = (e < num_experts) ? expf(vals[j] - rmax) : 0.0f;
            vals[j] = ev;
            psum += ev;
        }
        float inv_s = wave32_sum(psum);
        inv_s = (inv_s > 0.0f) ? (1.0f / inv_s) : 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            uint32_t e = j * 32u + lane;
            float v = (e < num_experts) ? (vals[j] * inv_s) : -1.0f;
            // NaN-safe (#18): a NaN row would leave `bi = 0xFFFFFFFF`, and that id indexes the
            // slot table / expert pool out of bounds (a page fault, surfacing as hipError_t=719).
            // Map non-finite weights to 0 so a bad row still routes to valid ids with weight 0.
            vals[j] = (e < num_experts && !(v >= 0.0f)) ? 0.0f : v;
        }

        uint32_t top_i[8];
        float top_w[8];
        float w_tot = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            float bv = -2.0f;
            uint32_t bi = 0xFFFFFFFFu;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                uint32_t e = j * 32u + lane;
                float v = vals[j];
                if (v > bv || (v == bv && e < bi)) {
                    bv = v;
                    bi = e;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor(bv, off, 32);
                uint32_t oi = __shfl_xor(bi, off, 32);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            top_i[k] = bi;
            top_w[k] = bv;
            w_tot += bv;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                if (j * 32u + lane == bi) vals[j] = -3.0f;  // below the -2 start: never re-picked
            }
        }
        if (lane < 8u) {
            uint32_t id = top_i[lane];
            float w = top_w[lane];
            if (do_norm && w_tot > 1e-12f) w /= w_tot;
            uint32_t* dst = route + static_cast<size_t>(r) * 16u;
            dst[lane] = id;
            reinterpret_cast<float*>(dst + 8u)[lane] = w;
            uint32_t q = r * 8u + lane;
            s_pe[q] = static_cast<uint16_t>(id);
            s_pw[q] = w;
            if (q < 32u) atomicOr(&s_mask_lo[id], 1u << q);
            else         atomicOr(&s_mask_hi[id], 1u << (q - 32u));
        }
    }
    __syncthreads();

    if (tid < np_total) {
        uint16_t e = s_pe[tid];
        reinterpret_cast<uint16_t*>(slot_ring + 64u)[tid] = e;
        reinterpret_cast<float*>(slot_ring + 192u)[tid] = s_pw[tid];
        s_is_miss[tid] = (e < num_experts && slot_table[e] == 0xFFFFFFFFu) ? 1u : 0u;
    }

    uint32_t cnt = 0u, nw = 0u;
    uint64_t hit_mask = 0ull;
    if (slot != 0xFFFFFFFFu) {
        hit_mask = static_cast<uint64_t>(s_mask_lo[tid]) | (static_cast<uint64_t>(s_mask_hi[tid]) << 32);
        cnt = static_cast<uint32_t>(__popcll(hit_mask));
        nw = (cnt + 15u) >> 4;
    }

    uint32_t w_inc = nw, o_inc = cnt;
    #pragma unroll
    for (uint32_t d = 1u; d < 32u; d <<= 1u) {
        uint32_t w_up = __shfl_up(w_inc, d, 32);
        uint32_t o_up = __shfl_up(o_inc, d, 32);
        if (lane >= d) { w_inc += w_up; o_inc += o_up; }
    }
    if (lane == 31u) { s_wsum[wid] = w_inc; s_osum[wid] = o_inc; }
    uint32_t wi0 = w_inc - nw;
    uint32_t off = o_inc - cnt;
    __syncthreads();

    if (tid == 0u) {
        uint32_t wt = 0u, ot = 0u;
        for (uint32_t w = 0u; w < 8u; ++w) {
            uint32_t wn = s_wsum[w], on = s_osum[w];
            s_wsum[w] = wt;
            s_osum[w] = ot;
            wt += wn;
            ot += on;
        }
        s_tot_nw = wt;

        uint32_t mc = 0u;
        uint32_t rmask = 0u;
        for (uint32_t idx = 0u; idx < np_total; ++idx) {
            if (s_is_miss[idx]) {
                s_miss_pairs[mc++] = static_cast<uint16_t>(idx);
                rmask |= (1u << (idx >> 3));
            }
        }
        uint32_t n_act = 0u;
        for (uint32_t r = 0u; r < rows; ++r) {
            if (rmask & (1u << r)) {
                s_act_rows[n_act++] = static_cast<uint8_t>(r);
            }
        }
        __hip_atomic_store(reinterpret_cast<uint32_t*>(slot_ring + 16u), mc, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(reinterpret_cast<uint32_t*>(slot_ring + 20u), rows, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        work[1023u] = mc;
        s_miss_cnt = mc;
        s_n_act = n_act;
    } else if (tid == 32u) {
        s_seq = (step_seq != 0ull)
            ? step_seq
            : __hip_atomic_load(reinterpret_cast<uint64_t*>(mapped_ring), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    __syncthreads();

    uint32_t mc = s_miss_cnt;
    if (mc > 0u) {
        if (tid < mc) {
            reinterpret_cast<uint16_t*>(slot_ring + 448u)[tid] = s_miss_pairs[tid];
        }
        uint32_t n_act = s_n_act;
        uint32_t n_blk_row = hidden >> 4;
        uint32_t total_blks = n_act * n_blk_row;
        int8_t* q8_dst = reinterpret_cast<int8_t*>(slot_ring + 576u);
        float* sc_dst = reinterpret_cast<float*>(slot_ring + 16960u);
        for (uint32_t idx = tid; idx < total_blks; idx += 256u) {
            uint32_t ar = idx / n_blk_row;
            uint32_t lb = idx - ar * n_blk_row;
            uint32_t r = static_cast<uint32_t>(s_act_rows[ar]);
            uint32_t b = r * n_blk_row + lb;
            const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(b) * 16u);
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
        __hip_atomic_store(reinterpret_cast<uint64_t*>(slot_ring + 0u), s_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }

    wi0 += s_wsum[wid];
    off += s_osum[wid];
    if (cnt > 0u) {
        uint32_t dst = off;
        uint64_t m = hit_mask;
        while (m != 0ull) {
            uint32_t q = static_cast<uint32_t>(__ffsll(static_cast<long long>(m)) - 1);
            pairs[dst++] = q;
            m &= m - 1ull;
        }
        for (uint32_t p = 0u; p < cnt; p += 16u) {
            uint32_t k = wi0 + (p >> 4);
            work[k * 4u + 0u] = slot;
            work[k * 4u + 1u] = off + p;
            work[k * 4u + 2u] = min(16u, cnt - p);
            work[k * 4u + 3u] = 0u;
        }
    }
    uint32_t tot_nw = s_tot_nw;
    for (uint32_t k = tot_nw + tid; k < np_total; k += 256u) {
        work[k * 4u + 0u] = 0u;
        work[k * 4u + 1u] = 0u;
        work[k * 4u + 2u] = 0u;
        work[k * 4u + 3u] = 0u;
    }

    if (!skip_x16) {
        const uint32_t n_x = rows * hidden;
        for (uint32_t i = tid; i < n_x; i += 256u) {
            x16[i] = static_cast<_Float16>(x[i]);
        }
    }
}

extern "C" __global__ void smalltide_qwen4_doorbell_wait_scatter_f32(
    float* __restrict__ moe_tmp,
    const uint8_t* __restrict__ mapped_ring,
    const uint32_t* __restrict__ d_mc_vram,
    uint32_t layer,
    uint32_t hidden,
    uint64_t step_seq
) {
    if (d_mc_vram != nullptr && *d_mc_vram == 0u) return;
    uint32_t tid = threadIdx.x;
    const uint8_t* slot = mapped_ring + 64ull + static_cast<size_t>(layer) * 545344ull;

    __shared__ uint32_t s_mc;
    __shared__ uint16_t s_pairs[64];
    if (tid == 0u) {
        uint32_t mc = (d_mc_vram != nullptr)
            ? *d_mc_vram
            : __hip_atomic_load(const_cast<uint32_t*>(reinterpret_cast<const uint32_t*>(slot + 16u)), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        s_mc = mc;
        if (mc > 0u) {
            uint64_t seq = (step_seq != 0ull)
                ? step_seq
                : __hip_atomic_load(const_cast<uint64_t*>(reinterpret_cast<const uint64_t*>(mapped_ring)), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            const uint64_t* done_ptr = reinterpret_cast<const uint64_t*>(slot + 8u);
            const uint32_t* abort_ptr = reinterpret_cast<const uint32_t*>(slot + 24u);
            uint32_t spins = 0u;
            // Stay safely under Windows WDDM's ~2 s TDR timeout (~0.5-1 us/spin over PCIe).
            while (__hip_atomic_load(const_cast<uint64_t*>(done_ptr), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
                __builtin_amdgcn_s_sleep(2);
                if ((++spins & 255u) == 0u) {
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
    // Ensure every wave invalidates L0 before reading host-written outputs from coherent mapped memory.
    if ((tid & 31u) == 0u) {
        (void)__hip_atomic_load(const_cast<uint64_t*>(reinterpret_cast<const uint64_t*>(slot + 8u)), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    if (tid < mc) {
        s_pairs[tid] = *reinterpret_cast<const volatile uint16_t*>(slot + 448u + tid * 2u);
    }
    __syncthreads();

    uint32_t h4 = hidden >> 2;
    const volatile float4* src_base = reinterpret_cast<const volatile float4*>(slot + 21056u);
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
