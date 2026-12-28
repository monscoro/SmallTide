// SmallTide CUDA Qwen4-35B-A3B (Qwen4MoeForConditionalGeneration) Kernels:
//   - Grouped RMSNorm with zero-centered weights: output = norm(x) * (1.0 + weight)
//   - 4-stream Hyper-Connections (GatedResidual): down/silu/up/sigmoid mix + 2*sigmoid inject
//   - Layer-1 PLE (Per-Layer N-gram Embedding) gating + dilated k=4, d=3 causal conv1d
//   - Gated DeltaNet (GDN): causal k=4 conv1d + SiLU, scalar-per-head decay/beta,
//     zero-barrier warp-only FP32 delta recurrence (decode, verify, and chunk prefill),
//     sigmoid-gated RMSNorm (1-centered weights)
//   - Qwen Sparse Attention (QSA): split Q/gate, q_norm/k_norm (1+w), 64-dim partial NeoX RoPE,
//     paged FP8 KV store, KPool-4 compressed indexer + top-512 group selection,
//     Split-K & causal sparse GQA (16Q / 2KV, head_dim=256) with fused sigmoid(gate)
//   - 256-expert Softmax Top-8 Router, 256-expert GPU MoE row grouper, and Shared Expert gate add
//
// Written in wave32-portable C++ so the ROCm HIP gfx1201 port (`qwen4_ops.hip`) is 1:1.

#pragma once

// =================================================================================================
// 1. Grouped Zero-Centered RMSNorm (`Qwen4MoeTextRMSNorm`: `norm(x) * (1.0 + weight)`)
// =================================================================================================

// Normalizes `x[rows, groups, group_size]` over each `group_size` slice and multiplies by
// `(1.0f + weight[w_idx])` where `w_idx = (weight_per_group ? g * group_size : 0) + d`.
// Grid: (groups, rows, 1), Block: 256 (or 128 when group_size <= 256).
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

// Expands `[rows, H]` -> `[rows, hc_count, H]` by repeating each token embedding `hc_count` times.
// Grid: ((H/4 + 255)/256, rows, 1), Block: 256.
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

// In-place `x[i] = silu(x[i] * scale)` over `n` floats.
// Grid: ((n + 255)/256, 1, 1), Block: 256.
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

// `out[r, d] = mean_{s=0..hc_count-1}(sigmoid(w_up[r, s, d]) * h_norm[r, s, d])`.
// Grid: ((H/4 + 255)/256, rows, 1), Block: 256.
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

// In-place `hyper[r, s, d] += y_eff[r, d] * (2.0 * sigmoid(inj_raw[r, s] / hc_count))`
// where `y_eff = y + sigmoid(shared_gate) * shared_out` (when `shared_out != nullptr`),
// AND optional fused next-subblock `h_norm_out[r, s, d] = rmsnorm(hyper[r, s, :]) * (1.0 + norm_w[s, d])`!
// Eliminates 80 RMSNorm + 40 shared_gate_add launches & DRAM round-trips per step!
// Grid: (hc_count, rows, 1), Block: 256.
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

    // Fast 2-float4/thread register path for `hidden == 2048` (`h4 == 512`): zero re-reads of `hyper`!
    float sq = 0.0f;
    float4 r0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 r1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (h4 == 512u) {
        float4 y0 = __ldg(yp + tid), h0 = hp[tid];
        float4 y1 = __ldg(yp + tid + 256u), h1 = hp[tid + 256u];
        if (has_sh) {
            float4 s0 = __ldg(sp + tid), s1 = __ldg(sp + tid + 256u);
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
        float4 w0 = __ldg(wp + tid);
        op[tid] = make_float4(r0.x * inv * (1.0f + w0.x), r0.y * inv * (1.0f + w0.y), r0.z * inv * (1.0f + w0.z), r0.w * inv * (1.0f + w0.w));
        float4 w1 = __ldg(wp + tid + 256u);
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

// Computes `gv[r, s, d] = sigmoid(gate[r, s]) * value[r, d]` where:
//   raw = dot(key_normed[r, s, :], query_normed[r, s, :]) / sqrt(hidden)
//   gate = sqrt(max(|raw|, 1e-6)) * sign(raw)
// Grid: (hc_count, rows, 1), Block: 256.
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

// Dilated causal depthwise conv1d (`kernel_size=4`, `dilation=3`, `state_len=9`) on `gv_norm [rows, dim]`
// with `weight [dim, 4]`, updating `state [9, dim]` in place, optional `hist [9 + rows, dim]` for rollback,
// and accumulating `hyper[r, c] += gv[r, c] + silu(conv_out)`.
// Grid: ((dim + 255)/256, 1, 1), Block: 256.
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
        // Dilated taps at t-9 (s[0]), t-6 (s[3]), t-3 (s[6]), t (xn)
        float y = fmaf(s[0], w.x, fmaf(s[3], w.y, fmaf(s[6], w.z, xn * w.w)));
        float sy = y / (1.0f + expf(-y));
        hyper[off] += gv[off] + sy;
        // Shift ring left by 1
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
// 4. Gated DeltaNet (GDN): Causal Conv1d+SiLU, Gate, Zero-Barrier Warp-Only Recurrence, RMSNormGated
// =================================================================================================

// Causal depthwise conv1d (`kernel_size=4, dilation=1`, `state [3, dim]`, `weight [dim, 4]`) + SiLU.
// Writes `out [rows, dim]` (may alias `x`), updates `state [3, dim]` in place, optional `hist [3 + rows, dim]`.
// Grid: ((dim + 255)/256, 1, 1), Block: 256.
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

    float4 w = reinterpret_cast<const float4*>(weight)[c];
    st_pdl_wait();

    float s0 = state[0u * dim + c];
    float s1 = state[1u * dim + c];
    float s2 = state[2u * dim + c];
    if (hist != nullptr) {
        hist[0u * dim + c] = s0;
        hist[1u * dim + c] = s1;
        hist[2u * dim + c] = s2;
    }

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

// Batched single-row causal depthwise conv1d (`k=4, d=1`, state `[3, dim]`) + SiLU across `batch_size <= 8` lanes.
// Grid: ((dim + 255)/256, batch_size, 1), Block: 256.
extern "C" __global__ void smalltide_qwen4_gdn_conv1d_silu_batch_f32(
    float* __restrict__ out,
    NcPtrBatch8 states,
    const float* __restrict__ x,
    const float* __restrict__ weight,
    uint32_t dim,
    uint32_t batch_size
) {
    uint32_t b = blockIdx.y;
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch_size || c >= dim) return;

    float4 w = reinterpret_cast<const float4*>(weight)[c];
    st_pdl_wait();

    float* state = reinterpret_cast<float*>(states.ptr[b]);
    size_t off = static_cast<size_t>(b) * dim + c;

    float s0 = state[0u * dim + c];
    float s1 = state[1u * dim + c];
    float s2 = state[2u * dim + c];
    float xv = x[off];
    float y = fmaf(s0, w.x, fmaf(s1, w.y, fmaf(s2, w.z, xv * w.w)));
    out[off] = y / (1.0f + expf(-y));
    state[0u * dim + c] = s1;
    state[1u * dim + c] = s2;
    state[2u * dim + c] = xv;
}

// 2D-parallel causal k=4 conv1d + SiLU for prefill (`rows >= 128`, `hist == nullptr`, `out != x`):
// Splits rows into 64-token tiles across blockIdx.y (1024 blocks vs 32 on 2048 rows -> 15x faster!).
// `state_in` is read-only here (no race between `blockIdx.y == 0` reading state and the last tile
// updating it); caller copies the final 3 raw input rows `x[rows-3..rows]` into `state` afterward.
// Grid: ((dim + 255)/256, (rows + 63)/64, 1), Block: 256.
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
        out[off] = y / (1.0f + __expf(-y));
        s0 = s1;
        s1 = s2;
        s2 = xv;
    }
}

// BF16-IO 2D-parallel causal k=4 conv1d + SiLU for prefill (`rows >= 128`, `out != x`).
// Cuts conv1d global memory traffic in half vs FP32 while keeping all conv/SiLU math and state in FP32.
// Grid: ((dim + 255)/256, (rows + 63)/64, 1), Block: 256.
extern "C" __global__ void smalltide_qwen4_gdn_conv1d_silu_prefill_bf16(
    uint16_t* __restrict__ out_bf16,
    const float* __restrict__ state_in,
    const uint16_t* __restrict__ x_bf16,
    const float* __restrict__ weight,
    uint32_t dim,
    uint32_t rows
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t r0 = blockIdx.y * 64u;
    if (c >= dim || r0 >= rows) return;
    uint32_t r_end = min(rows, r0 + 64u);

    auto bf16_to_f32 = [](uint16_t b) -> float {
        return __uint_as_float(static_cast<uint32_t>(b) << 16);
    };

    float s0, s1, s2;
    if (r0 == 0u) {
        s0 = state_in[0u * dim + c];
        s1 = state_in[1u * dim + c];
        s2 = state_in[2u * dim + c];
    } else {
        s0 = bf16_to_f32(x_bf16[static_cast<size_t>(r0 - 3u) * dim + c]);
        s1 = bf16_to_f32(x_bf16[static_cast<size_t>(r0 - 2u) * dim + c]);
        s2 = bf16_to_f32(x_bf16[static_cast<size_t>(r0 - 1u) * dim + c]);
    }
    float4 w = reinterpret_cast<const float4*>(weight)[c];

    for (uint32_t r = r0; r < r_end; ++r) {
        size_t off = static_cast<size_t>(r) * dim + c;
        float xv = bf16_to_f32(x_bf16[off]);
        float y = fmaf(s0, w.x, fmaf(s1, w.y, fmaf(s2, w.z, xv * w.w)));
        out_bf16[off] = f32_to_bf16_rne(y / (1.0f + __expf(-y)));
        s0 = s1;
        s1 = s2;
        s2 = xv;
    }
}

// Copies final 3 raw BF16 conv1d input rows into exact FP32 conv state `[3, dim]`.
// Grid: ((dim + 255)/256, 1, 1), Block: 256.
extern "C" __global__ void smalltide_qwen4_gdn_conv1d_state_from_bf16(
    float* __restrict__ state_out,
    const uint16_t* __restrict__ x_bf16,
    uint32_t dim,
    uint32_t rows
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim || rows < 3u) return;
    state_out[0u * dim + c] = __uint_as_float(static_cast<uint32_t>(x_bf16[static_cast<size_t>(rows - 3u) * dim + c]) << 16);
    state_out[1u * dim + c] = __uint_as_float(static_cast<uint32_t>(x_bf16[static_cast<size_t>(rows - 2u) * dim + c]) << 16);
    state_out[2u * dim + c] = __uint_as_float(static_cast<uint32_t>(x_bf16[static_cast<size_t>(rows - 1u) * dim + c]) << 16);
}

// Computes GDN per-head gates for `rows` tokens and `num_v_heads` (32) heads:
//   beta[r, h] = sigmoid(b_raw[r, h])
//   g[r, h]    = -expf(A_log[h]) * softplus(a_raw[r, h] + dt_bias[h])
// Grid: ((rows * num_v_heads + 255)/256, 1, 1), Block: 256.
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
    // Numerically stable softplus(a) = (a > 20) ? a : log1pf(expf(a))
    float sp = (a > 20.0f) ? a : log1pf(expf(a));
    g_out[idx] = -expf(a_log[h]) * sp;
    beta_out[idx] = sigmoid_f32(b_raw[idx]);
}

// Fused GDN `conv1d_silu` + `gdn_gate` in ONE launch (`rows <= 16`, kills 30 launches/step!):
// Blocks `0 .. dim_blocks-1` run `conv1d_silu`; block `dim_blocks` runs `gdn_gate` concurrently on an idle SM!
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
    float4 w = __ldg(reinterpret_cast<const float4*>(weight) + c);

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

// Zero-barrier warp-only FP32 Gated DeltaNet recurrence for decode (`rows=1`), verify (`rows<=16`),
// AND chunked prefill (`rows=1..1024`)!
// - `qkv_conv`: `[rows, 2*key_dim + value_dim]` = `[rows, 8192]` where `key_dim = 16*128 = 2048`, `value_dim = 32*128 = 4096`
// - `beta`, `g`: `[rows, 32]` f32
// - `state_in`, `state_out`: `[32, 128_v, 128_k]` f32 (v-major for coalesced float4 over k; may alias!)
// - `out`: `[rows, 32, 128_v]` f32
// Each warp owns 4 `v` columns (`v0..v0+3`) and all 128 `k` dims (4 k-elems/lane via float4).
// Block: 128 threads (4 warps = 16 v-cols/block), Grid: (num_v_heads=32, 128/16=8, 1) -> 256 blocks!
extern "C" __global__ __launch_bounds__(128, 4) void smalltide_qwen4_gdn_recurrent_f32(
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
    uint32_t v_blk = blockIdx.y; // 0..7 (16 v-cols each)
    if (hv >= num_v_heads) return;

    uint32_t warp = threadIdx.x >> 5; // 0..3
    uint32_t lane = threadIdx.x & 31u; // 0..31 -> k = lane*4 .. lane*4+3
    uint32_t v0 = v_blk * 16u + warp * 4u;
    // Grouped Value Attention: repeat_interleave(num_v_heads / num_k_heads)
    uint32_t hk = hv / (num_v_heads / num_k_heads);

    const uint32_t key_dim = num_k_heads * 128u;
    const uint32_t val_dim = num_v_heads * 128u;
    const uint32_t qkv_stride = 2u * key_dim + val_dim;

    // Load 4 rows of S[hv, v0..v0+3, k0..k0+3] into registers (16 floats/lane)
    size_t s_head_base = static_cast<size_t>(hv) * 128u * 32u; // in float4 units
    const float4* sin4 = reinterpret_cast<const float4*>(state_in) + s_head_base;
    float4 s0 = sin4[static_cast<size_t>(v0 + 0u) * 32u + lane];
    float4 s1 = sin4[static_cast<size_t>(v0 + 1u) * 32u + lane];
    float4 s2 = sin4[static_cast<size_t>(v0 + 2u) * 32u + lane];
    float4 s3 = sin4[static_cast<size_t>(v0 + 3u) * 32u + lane];

    const float inv_sqrt_d = 0.08838834764831845f; // 1 / sqrt(128)

    for (uint32_t t = 0u; t < rows; ++t) {
        const float* row_ptr = qkv_conv + static_cast<size_t>(t) * qkv_stride;
        const float4* q4p = reinterpret_cast<const float4*>(row_ptr + static_cast<size_t>(hk) * 128u);
        const float4* k4p = reinterpret_cast<const float4*>(row_ptr + key_dim + static_cast<size_t>(hk) * 128u);
        float4 qv = __ldg(q4p + lane);
        float4 kv = __ldg(k4p + lane);

        // L2-normalize q and k in fp32 (eps = 1e-6), scale q by 1/sqrt(128)
        float qsq = fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w)));
        float ksq = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w)));
        float q_inv = rsqrtf(wave32_sum(qsq) + 1e-6f) * inv_sqrt_d;
        float k_inv = rsqrtf(wave32_sum(ksq) + 1e-6f);
        qv.x *= q_inv; qv.y *= q_inv; qv.z *= q_inv; qv.w *= q_inv;
        kv.x *= k_inv; kv.y *= k_inv; kv.z *= k_inv; kv.w *= k_inv;

        float decay = expf(__ldg(g + static_cast<size_t>(t) * num_v_heads + hv));
        float bt = __ldg(beta + static_cast<size_t>(t) * num_v_heads + hv);
        float4 vv = __ldg(reinterpret_cast<const float4*>(row_ptr + 2u * key_dim + static_cast<size_t>(hv) * 128u + v0));

        // Decay state: S *= exp(g)
        s0.x *= decay; s0.y *= decay; s0.z *= decay; s0.w *= decay;
        s1.x *= decay; s1.y *= decay; s1.z *= decay; s1.w *= decay;
        s2.x *= decay; s2.y *= decay; s2.z *= decay; s2.w *= decay;
        s3.x *= decay; s3.y *= decay; s3.z *= decay; s3.w *= decay;

        // kv_mem = sum_k(S * k)
        float m0 = wave32_sum(fmaf(s0.x, kv.x, fmaf(s0.y, kv.y, fmaf(s0.z, kv.z, s0.w * kv.w))));
        float m1 = wave32_sum(fmaf(s1.x, kv.x, fmaf(s1.y, kv.y, fmaf(s1.z, kv.z, s1.w * kv.w))));
        float m2 = wave32_sum(fmaf(s2.x, kv.x, fmaf(s2.y, kv.y, fmaf(s2.z, kv.z, s2.w * kv.w))));
        float m3 = wave32_sum(fmaf(s3.x, kv.x, fmaf(s3.y, kv.y, fmaf(s3.z, kv.z, s3.w * kv.w))));

        // delta = (v - kv_mem) * beta; S += k * delta
        float d0 = (vv.x - m0) * bt;
        float d1 = (vv.y - m1) * bt;
        float d2 = (vv.z - m2) * bt;
        float d3 = (vv.w - m3) * bt;

        s0.x = fmaf(kv.x, d0, s0.x); s0.y = fmaf(kv.y, d0, s0.y); s0.z = fmaf(kv.z, d0, s0.z); s0.w = fmaf(kv.w, d0, s0.w);
        s1.x = fmaf(kv.x, d1, s1.x); s1.y = fmaf(kv.y, d1, s1.y); s1.z = fmaf(kv.z, d1, s1.z); s1.w = fmaf(kv.w, d1, s1.w);
        s2.x = fmaf(kv.x, d2, s2.x); s2.y = fmaf(kv.y, d2, s2.y); s2.z = fmaf(kv.z, d2, s2.z); s2.w = fmaf(kv.w, d2, s2.w);
        s3.x = fmaf(kv.x, d3, s3.x); s3.y = fmaf(kv.y, d3, s3.y); s3.z = fmaf(kv.z, d3, s3.z); s3.w = fmaf(kv.w, d3, s3.w);

        // o = sum_k(S * q)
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

// Per-head standard RMSNorm (1-centered `weight [128]`) * `sigmoid(z)` (or `silu(z)` if `use_silu != 0`).
// `o`, `z`: `[rows, num_v_heads, 128]`.
// Grid: (num_v_heads, rows, 1), Block: 32 (1 warp per head, 4 elems/lane).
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
// 5. Qwen Sparse Attention (QSA): Prep + Partial RoPE + Paged FP8 KV + KPool-4 Indexer + Sparse GQA
// =================================================================================================

#define QWEN4_KV_PAGE_POS 64u

// Splits `qg [rows, 16, 512]` into `q_out [rows, 16, 256]` + `gate_out [rows, 16, 256]`,
// applies `q_norm` (1+w) and `k_norm` (1+w), applies 64-dim partial NeoX RoPE (`rotary_dim=64`, `theta`),
// and quantizes `k [rows, 2, 256]` & `v [rows, 2, 256]` into paged FP8 KV cache (`page_table [max_pages]`).
// Grid: (16 + 2 = 18, rows, 1), Block: 64 (2 warps per 256-dim head, 4 elems/thread).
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

    uint32_t tid = threadIdx.x; // 0..63
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5; // 0 or 1
    uint32_t pos = pos0 + r;

    __shared__ float s_buf[256];
    __shared__ float s_warp[2];
    __shared__ float s_val;

    if (b < n_q_heads) {
        uint32_t h = b;
        // qg_in layout: [r, h, 512] where [0..256] is q and [256..512] is gate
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
        float4 qn = make_float4(
            qv.x * inv * (1.0f + nw.x),
            qv.y * inv * (1.0f + nw.y),
            qv.z * inv * (1.0f + nw.z),
            qv.w * inv * (1.0f + nw.w)
        );
        reinterpret_cast<float4*>(s_buf)[tid] = qn;
        __syncthreads();

        // 64-dim partial NeoX RoPE on dims [0..64]: pairs (i, i + 32) for i in 0..31
        // Interleaved 3D M-RoPE (section [11, 11, 10] -> axis = tid % 3) when pos_thw != nullptr.
        if (tid < 32u) {
            float inv_freq = exp2f(-log2_theta * (2.0f * static_cast<float>(tid)) / 64.0f);
            float p_rope = (pos_thw != nullptr)
                ? static_cast<float>(pos_thw[static_cast<size_t>(r) * 3u + (tid % 3u)])
                : static_cast<float>(static_cast<int32_t>(pos) + rope_delta);
            float ang = p_rope * inv_freq;
            float cs, sn;
            __sincosf(ang, &sn, &cs);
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

        // k_norm (1+w)
        float sq = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w)));
        sq = wave32_sum(sq);
        if (lane == 0u) s_warp[wid] = sq;
        __syncthreads();
        if (tid == 0u) s_val = rsqrtf((s_warp[0] + s_warp[1]) * (1.0f / 256.0f) + eps);
        __syncthreads();
        float inv = s_val;

        float4 nw = reinterpret_cast<const float4*>(k_norm_w)[tid];
        float4 kn = make_float4(
            kv.x * inv * (1.0f + nw.x),
            kv.y * inv * (1.0f + nw.y),
            kv.z * inv * (1.0f + nw.z),
            kv.w * inv * (1.0f + nw.w)
        );
        reinterpret_cast<float4*>(s_buf)[tid] = kn;
        __syncthreads();

        // 64-dim partial NeoX RoPE on K[0..64]
        if (tid < 32u) {
            float inv_freq = exp2f(-log2_theta * (2.0f * static_cast<float>(tid)) / 64.0f);
            float p_rope = (pos_thw != nullptr)
                ? static_cast<float>(pos_thw[static_cast<size_t>(r) * 3u + (tid % 3u)])
                : static_cast<float>(static_cast<int32_t>(pos) + rope_delta);
            float ang = p_rope * inv_freq;
            float cs, sn;
            __sincosf(ang, &sn, &cs);
            float x0 = s_buf[tid];
            float x1 = s_buf[tid + 32u];
            s_buf[tid]       = x0 * cs - x1 * sn;
            s_buf[tid + 32u] = x1 * cs + x0 * sn;
        }
        __syncthreads();

        float4 kr = reinterpret_cast<const float4*>(s_buf)[tid];
        // Compute per-head absmax for K and V -> FP8 E4M3FN
        float kamax = fmaxf(fmaxf(fabsf(kr.x), fabsf(kr.y)), fmaxf(fabsf(kr.z), fabsf(kr.w)));
        float vamax = fmaxf(fmaxf(fabsf(vv.x), fabsf(vv.y)), fmaxf(fabsf(vv.z), fabsf(vv.w)));
        for (int off = 16; off > 0; off >>= 1) {
            kamax = fmaxf(kamax, __shfl_xor_sync(0xFFFFFFFFu, kamax, off));
            vamax = fmaxf(vamax, __shfl_xor_sync(0xFFFFFFFFu, vamax, off));
        }
        __shared__ float s_km[2], s_vm[2];
        if (lane == 0u) { s_km[wid] = kamax; s_vm[wid] = vamax; }
        __syncthreads();
        float ksc = fmaxf(fmaxf(s_km[0], s_km[1]) * (1.0f / 448.0f), 1e-12f);
        float vsc = fmaxf(fmaxf(s_vm[0], s_vm[1]) * (1.0f / 448.0f), 1e-12f);
        float kinv = 1.0f / ksc;
        float vinv = 1.0f / vsc;

        // Paged slot address: page_table[pos / 64] * 64 + (pos % 64)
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

// QSA Indexer Prep:
// - Processes `index_qk [rows, 640]` -> `iq_out [rows, 4, 128]` (q_layernorm (1+w) + 64-dim partial RoPE)
// - Maintains raw `ik_tail [4, 128]` (for positions `floor(pos/4)*4 .. pos`) and whenever a 4-token group
//   completes (`(pos + 1) % 4 == 0`), computes mean(4 raw keys) -> k_layernorm (1+w) -> 64-dim partial RoPE
//   at group's start position `g * 4` -> writes FP16 `ik_comp[g, 128]`!
// Grid: (5, rows, 1) — blocks 0..3 handle the 4 iq heads in parallel; block 4 handles ik_tail & ik_comp (sequential across rows in a separate tiny kernel below!).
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
    uint32_t h = blockIdx.x; // 0..3
    uint32_t r = blockIdx.y;
    if (h >= 4u || r >= rows) return;

    uint32_t lane = threadIdx.x & 31u; // 32 threads, 4 elems/lane = 128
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
    __syncwarp();

    float inv_freq = exp2f(-log2_theta * (2.0f * static_cast<float>(lane)) / 64.0f);
    float p_rope = (pos_thw != nullptr)
        ? static_cast<float>(pos_thw[static_cast<size_t>(r) * 3u + (lane % 3u)])
        : static_cast<float>(static_cast<int32_t>(pos0 + r) + rope_delta);
    float ang = p_rope * inv_freq;
    float cs, sn;
    __sincosf(ang, &sn, &cs);
    float x0 = s_q[lane];
    float x1 = s_q[lane + 32u];
    s_q[lane]       = x0 * cs - x1 * sn;
    s_q[lane + 32u] = x1 * cs + x0 * sn;
    __syncwarp();

    float* dst = iq_out + (static_cast<size_t>(r) * 4u + h) * 128u;
    reinterpret_cast<float4*>(dst)[lane] = reinterpret_cast<const float4*>(s_q)[lane];
}

// Updates `ik_tail [4, 128]` and writes completed compressed keys into FP16 `ik_comp [max_groups, 128]`.
// Grid: (1, 1, 1), Block: 32 (single warp, 4 elems/lane = 128; fast even for 1024-tok prefill: ~20 us).
extern "C" __global__ void smalltide_qwen4_qsa_indexer_k_f32(
    __half* __restrict__ ik_comp,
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
            __syncwarp();

            float p_rope = (pos_thw != nullptr)
                ? static_cast<float>(pos_thw[static_cast<size_t>(r >= 3u ? (r - 3u) : 0u) * 3u + (lane % 3u)])
                : static_cast<float>(static_cast<int32_t>(grp * 4u) + rope_delta);
            float ang = p_rope * inv_freq;
            float cs, sn;
            __sincosf(ang, &sn, &cs);
            float x0 = s_k[lane];
            float x1 = s_k[lane + 32u];
            s_k[lane]       = x0 * cs - x1 * sn;
            s_k[lane + 32u] = x1 * cs + x0 * sn;
            __syncwarp();

            float4 out4 = reinterpret_cast<const float4*>(s_k)[lane];
            __half* dst = ik_comp + static_cast<size_t>(grp) * 128u + lane * 4u;
            dst[0] = __float2half_rn(out4.x);
            dst[1] = __float2half_rn(out4.y);
            dst[2] = __float2half_rn(out4.z);
            dst[3] = __float2half_rn(out4.w);
        }
    }

    reinterpret_cast<float4*>(ik_tail + 0u * 128u)[lane] = t0;
    reinterpret_cast<float4*>(ik_tail + 1u * 128u)[lane] = t1;
    reinterpret_cast<float4*>(ik_tail + 2u * 128u)[lane] = t2;
    reinterpret_cast<float4*>(ik_tail + 3u * 128u)[lane] = t3;
}

// Scores all complete compressed groups `g in 0..complete_groups` for each row `r`:
//   score[r, g] = sum_{h=0..3} relu(dot(iq[r, h], ik_comp[g])) / sqrt(128)
// Grid: ((max_groups + 7)/8, rows, 1), Block: 256 (8 warps, 1 warp per group).
extern "C" __global__ void smalltide_qwen4_qsa_indexer_score_f32(
    float* __restrict__ scores_out,
    const float* __restrict__ iq,
    const __half* __restrict__ ik_comp,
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

    const __half* kp = ik_comp + static_cast<size_t>(g) * 128u + lane * 4u;
    float4 kv = make_float4(__half2float(kp[0]), __half2float(kp[1]), __half2float(kp[2]), __half2float(kp[3]));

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

// Selects top-`budget_groups` (512) group indices from `scores [rows, score_stride]` using
// 256-thread radix/threshold histogram + exact extraction (fast even at 128K context = 32K groups!).
// Grid: (rows, 1, 1), Block: 256.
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
    if (complete_groups <= budget_groups) return; // dense path handles all tokens directly

    const float* sc = scores + static_cast<size_t>(r) * score_stride;
    uint32_t* dst = topk_out + static_cast<size_t>(r) * budget_groups;
    uint32_t tid = threadIdx.x;

    // 4-pass 8-bit MSB radix select over order-preserving float keys (scores >= 0.0f, so raw IEEE bits are monotonic!)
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
    // Pass 1: emit all strictly greater than thresh
    for (uint32_t g = tid; g < complete_groups; g += 256u) {
        if (__float_as_uint(sc[g]) > thresh) {
            uint32_t idx = atomicAdd(&s_write, 1u);
            if (idx < budget_groups) dst[idx] = g;
        }
    }
    __syncthreads();
    // Pass 2: fill remaining ties equal to thresh
    for (uint32_t g = tid; g < complete_groups; g += 256u) {
        if (__float_as_uint(sc[g]) == thresh) {
            uint32_t idx = atomicAdd(&s_write, 1u);
            if (idx < budget_groups) dst[idx] = g;
        }
    }
}

// QSA Split-K FlashAttention over paged FP8 KV cache (`head_dim = 256`, `16Q / 2KV`, `scale = 1/16`),
// supporting BOTH dense causal (`complete_groups <= budget_groups`) AND sparse (`topk_groups[r, 512]` + tail).
// When `num_splits == 1`, writes final `out * sigmoid(gate)` directly!
// When `num_splits > 1`, writes `(part_o, part_m, part_l)` for `smalltide_qwen4_qsa_attn_reduce_f32`.
// Zero-barrier Wave32 GQA-4 L1-shared QSA Split-K FlashAttention over paged FP8 KV (`head_dim=256`, `16Q/2KV`).
// Block: 128 threads = 4 warps (4 Q heads sharing the EXACT same KV head in L1 cache!), 8 dims/lane (2 float4s).
// ZERO __syncthreads(), ZERO shared memory inside KV loop -> 3-4x faster on prefill AND decode!
// Grid: (n_q_heads / 4 = 4, rows, num_splits).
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
    uint32_t warp = threadIdx.x >> 5; // 0..3 -> 4 Q heads sharing same KV head!
    uint32_t lane = threadIdx.x & 31u; // 0..31 -> dims [lane*4..+4] and [(lane+32)*4..+4]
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
    const float scale = 0.0625f; // 1 / sqrt(256)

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
        float4 k0 = decode_fp8x4(__ldg(kp + lane));
        float4 k1 = decode_fp8x4(__ldg(kp + lane + 32u));
        float4 v0 = decode_fp8x4(__ldg(vp + lane));
        float4 v1 = decode_fp8x4(__ldg(vp + lane + 32u));
        float ksc = __ldg(k_scales + head_slot);
        float vsc = __ldg(v_scales + head_slot);

        float dot = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y, fmaf(q0.z, k0.z, q0.w * k0.w)));
        dot = fmaf(q1.x, k1.x, fmaf(q1.y, k1.y, fmaf(q1.z, k1.z, fmaf(q1.w, k1.w, dot))));
        float logit = wave32_sum(dot) * ksc * scale;

        float m_new = fmaxf(m_cur, logit);
        float alpha = __expf(m_cur - m_new);
        float p = __expf(logit - m_new);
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

// Reduces Split-K QSA partials + multiplies by `sigmoid(gate)`.
// Grid: (n_q_heads=16, rows, 1), Block: 64.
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

// Tsuki `--attn-value-targets` helper (dream only, never launched while serving):
// writes the causal attention probabilities `probs [rows * n_q_heads, n_cols]`
// (row = r * n_q_heads + qh, column = absolute KV position) using the SAME FP8-K logits and the SAME
// dense / sparse (top-k groups + tail) key set as `smalltide_qwen4_qsa_attn_split_f32`.
// The caller zeroes `probs` first, so unselected positions stay 0.
// Grid: (n_q_heads, rows, 1), Block: 32 (one warp, 8 dims per lane).
extern "C" __global__ void smalltide_qwen4_qsa_attn_probs_f32(
    float* __restrict__ probs,
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const float* __restrict__ k_scales,
    const uint32_t* __restrict__ page_table,
    const uint32_t* __restrict__ topk_groups,
    uint32_t n_q_heads,
    uint32_t n_kv_heads,
    uint32_t pos0,
    uint32_t rows,
    uint32_t budget_groups,
    uint32_t n_cols
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t qh = blockIdx.x;
    uint32_t r = blockIdx.y;
    if (qh >= n_q_heads || r >= rows) return;

    uint32_t kvh = qh / (n_q_heads / n_kv_heads);
    uint32_t pos = pos0 + r;
    uint32_t complete_groups = (pos + 1u) >> 2;
    bool is_sparse = (topk_groups != nullptr) && (complete_groups > budget_groups);
    uint32_t tail_start = complete_groups << 2;
    uint32_t tail_len = (pos + 1u) - tail_start;
    uint32_t sparse_main = budget_groups * 4u;
    uint32_t n_keys = is_sparse ? (sparse_main + tail_len) : (pos + 1u);
    const uint32_t* tg_row = is_sparse ? (topk_groups + static_cast<size_t>(r) * budget_groups) : nullptr;

    const float4* q4p = reinterpret_cast<const float4*>(q + (static_cast<size_t>(r) * n_q_heads + qh) * 256u);
    const float4 q0 = q4p[lane];
    const float4 q1 = q4p[lane + 32u];
    const float scale = 0.0625f; // 1 / sqrt(256)
    float* prow = probs + (static_cast<size_t>(r) * n_q_heads + qh) * n_cols;

    // Pass 1: raw logits (lane 0 stores) + running max.
    float m_cur = -1e30f;
    for (uint32_t ki = 0u; ki < n_keys; ++ki) {
        uint32_t kv_pos;
        if (is_sparse) {
            kv_pos = (ki < sparse_main) ? ((tg_row[ki >> 2] << 2) | (ki & 3u)) : (tail_start + (ki - sparse_main));
        } else {
            kv_pos = ki;
        }
        uint32_t phys_pos = page_table[kv_pos / QWEN4_KV_PAGE_POS] * QWEN4_KV_PAGE_POS + (kv_pos % QWEN4_KV_PAGE_POS);
        size_t head_slot = static_cast<size_t>(phys_pos) * n_kv_heads + kvh;
        const uint32_t* kp = reinterpret_cast<const uint32_t*>(k_cache + head_slot * 256u);
        float4 k0 = decode_fp8x4(__ldg(kp + lane));
        float4 k1 = decode_fp8x4(__ldg(kp + lane + 32u));
        float ksc = __ldg(k_scales + head_slot);
        float dot = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y, fmaf(q0.z, k0.z, q0.w * k0.w)));
        dot = fmaf(q1.x, k1.x, fmaf(q1.y, k1.y, fmaf(q1.z, k1.z, fmaf(q1.w, k1.w, dot))));
        float logit = wave32_sum(dot) * ksc * scale;
        m_cur = fmaxf(m_cur, logit);
        if (lane == 0u && kv_pos < n_cols) prow[kv_pos] = logit;
    }
    __syncwarp();

    // Pass 2: exp(logit - max) in place (lane-strided) + warp sum.
    float l_part = 0.0f;
    for (uint32_t ki = lane; ki < n_keys; ki += 32u) {
        uint32_t kv_pos;
        if (is_sparse) {
            kv_pos = (ki < sparse_main) ? ((tg_row[ki >> 2] << 2) | (ki & 3u)) : (tail_start + (ki - sparse_main));
        } else {
            kv_pos = ki;
        }
        if (kv_pos < n_cols) {
            float p = __expf(prow[kv_pos] - m_cur);
            prow[kv_pos] = p;
            l_part += p;
        }
    }
    float l_tot = wave32_sum(l_part);
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;

    // Pass 3: normalize.
    for (uint32_t ki = lane; ki < n_keys; ki += 32u) {
        uint32_t kv_pos;
        if (is_sparse) {
            kv_pos = (ki < sparse_main) ? ((tg_row[ki >> 2] << 2) | (ki & 3u)) : (tail_start + (ki - sparse_main));
        } else {
            kv_pos = ki;
        }
        if (kv_pos < n_cols) prow[kv_pos] *= inv_l;
    }
}

// Tsuki `--attn-query-targets` helper (dream only, never launched while serving):
// exact token-local VJP of `smalltide_qwen4_qsa_attn_split_f32` w.r.t. the (normed, rotated) query,
// with the cached K / V held fixed. `u [rows, n_q_heads, 256]` is the cotangent of the attention
// output BEFORE the sigmoid gate. With p = softmax(scale * q.k_j) and a_j = <u, v_j>:
//   dq = scale * (sum_j p_j a_j k_j - (sum_j p_j a_j) (sum_j p_j k_j))
// Grid: (n_q_heads, rows, 1), Block: 32 (one warp, 8 dims per lane).
extern "C" __global__ void smalltide_qwen4_qsa_query_vjp_f32(
    float* __restrict__ dq,
    const float* __restrict__ u,
    const float* __restrict__ q,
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
    uint32_t budget_groups
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t qh = blockIdx.x;
    uint32_t r = blockIdx.y;
    if (qh >= n_q_heads || r >= rows) return;

    uint32_t kvh = qh / (n_q_heads / n_kv_heads);
    uint32_t pos = pos0 + r;
    uint32_t complete_groups = (pos + 1u) >> 2;
    bool is_sparse = (topk_groups != nullptr) && (complete_groups > budget_groups);
    uint32_t tail_start = complete_groups << 2;
    uint32_t tail_len = (pos + 1u) - tail_start;
    uint32_t sparse_main = budget_groups * 4u;
    uint32_t n_keys = is_sparse ? (sparse_main + tail_len) : (pos + 1u);
    const uint32_t* tg_row = is_sparse ? (topk_groups + static_cast<size_t>(r) * budget_groups) : nullptr;

    size_t row_off = (static_cast<size_t>(r) * n_q_heads + qh) * 256u;
    const float4 q0 = reinterpret_cast<const float4*>(q + row_off)[lane];
    const float4 q1 = reinterpret_cast<const float4*>(q + row_off)[lane + 32u];
    const float4 u0 = reinterpret_cast<const float4*>(u + row_off)[lane];
    const float4 u1 = reinterpret_cast<const float4*>(u + row_off)[lane + 32u];
    const float scale = 0.0625f; // 1 / sqrt(256)

    float m_cur = -1e30f, l_cur = 0.0f, a_cur = 0.0f;
    float sk[8], sak[8]; // sum p k, sum p a k (this lane's 8 dims)
    for (int d = 0; d < 8; ++d) { sk[d] = 0.0f; sak[d] = 0.0f; }

    for (uint32_t ki = 0u; ki < n_keys; ++ki) {
        uint32_t kv_pos;
        if (is_sparse) {
            kv_pos = (ki < sparse_main) ? ((tg_row[ki >> 2] << 2) | (ki & 3u)) : (tail_start + (ki - sparse_main));
        } else {
            kv_pos = ki;
        }
        uint32_t phys_pos = page_table[kv_pos / QWEN4_KV_PAGE_POS] * QWEN4_KV_PAGE_POS + (kv_pos % QWEN4_KV_PAGE_POS);
        size_t head_slot = static_cast<size_t>(phys_pos) * n_kv_heads + kvh;
        const uint32_t* kp = reinterpret_cast<const uint32_t*>(k_cache + head_slot * 256u);
        const uint32_t* vp = reinterpret_cast<const uint32_t*>(v_cache + head_slot * 256u);
        float4 k0 = decode_fp8x4(__ldg(kp + lane));
        float4 k1 = decode_fp8x4(__ldg(kp + lane + 32u));
        float4 v0 = decode_fp8x4(__ldg(vp + lane));
        float4 v1 = decode_fp8x4(__ldg(vp + lane + 32u));
        float ksc = __ldg(k_scales + head_slot);
        float vsc = __ldg(v_scales + head_slot);

        float dot = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y, fmaf(q0.z, k0.z, q0.w * k0.w)));
        dot = fmaf(q1.x, k1.x, fmaf(q1.y, k1.y, fmaf(q1.z, k1.z, fmaf(q1.w, k1.w, dot))));
        float logit = wave32_sum(dot) * ksc * scale;
        float av = fmaf(u0.x, v0.x, fmaf(u0.y, v0.y, fmaf(u0.z, v0.z, u0.w * v0.w)));
        av = fmaf(u1.x, v1.x, fmaf(u1.y, v1.y, fmaf(u1.z, v1.z, fmaf(u1.w, v1.w, av))));
        float a = wave32_sum(av) * vsc;

        float m_new = fmaxf(m_cur, logit);
        float alpha = __expf(m_cur - m_new);
        float p = __expf(logit - m_new);
        float pk = p * ksc;
        float pak = pk * a;
        const float kd[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
        for (int d = 0; d < 8; ++d) {
            sk[d] = fmaf(pk, kd[d], sk[d] * alpha);
            sak[d] = fmaf(pak, kd[d], sak[d] * alpha);
        }
        a_cur = fmaf(p, a, a_cur * alpha);
        l_cur = l_cur * alpha + p;
        m_cur = m_new;
    }

    float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
    float a_mean = a_cur * inv_l;
    float out[8];
    for (int d = 0; d < 8; ++d) out[d] = scale * inv_l * (sak[d] - a_mean * sk[d]);
    float4* op = reinterpret_cast<float4*>(dq + row_off);
    op[lane] = make_float4(out[0], out[1], out[2], out[3]);
    op[lane + 32u] = make_float4(out[4], out[5], out[6], out[7]);
}

// =================================================================================================
// 6. MoE: 256-Expert Softmax Top-8 Router, 256-Expert GPU Row Grouper, Shared Expert Gate Add
// =================================================================================================

// Softmax over `num_experts` (256) logits in f32 -> top-8 `(id, weight)` -> optional `norm_topk_prob`.
// Writes `route [rows, row_stride_words]` where words `[0..8]` are `u32` expert IDs and `[8..16]` are `f32` weights.
// Grid: (rows, 1, 1), Block: 256.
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

    // Max across 256 threads
    float wmax = lg;
    for (int off = 16; off > 0; off >>= 1) wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFFu, wmax, off));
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

    // Fast 8-pass parallel warp-argmax over 256 experts (replaces O(N^2) 256-iter SMEM rank loop!).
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
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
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

// 256-expert version of `smalltide_moe_group_rows3`: converts `x` -> `x16` AND builds `(work, pairs)`
// descriptor for WMMA2 / Blackwell native FP4 grouped MoE over all 256 experts (`rows <= 64`).
// Grid: (1, 1, 1), Block: 256.
extern "C" __global__ void smalltide_qwen4_moe_group_rows_256(
    uint32_t* __restrict__ work,
    uint32_t* __restrict__ pairs,
    const uint32_t* __restrict__ route,
    const uint32_t* __restrict__ slot_table,
    uint32_t rows,
    __half* __restrict__ x16,
    const float* __restrict__ x,
    uint32_t n_x
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t n4 = n_x >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    uint2* x16_2 = reinterpret_cast<uint2*>(x16);
    for (uint32_t i = tid; i < n4; i += 256u) {
        float4 fv = x4[i];
        __half2 h0 = __float22half2_rn(make_float2(fv.x, fv.y));
        __half2 h1 = __float22half2_rn(make_float2(fv.z, fv.w));
        x16_2[i] = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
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

    // 8-warp exclusive prefix sum over all 256 experts
    const uint32_t lane = tid & 31u, wid = tid >> 5;
    uint32_t w_inc = nw, o_inc = cnt;
    #pragma unroll
    for (uint32_t d = 1u; d < 32u; d <<= 1u) {
        uint32_t w_up = __shfl_up_sync(0xFFFFFFFFu, w_inc, d);
        uint32_t o_up = __shfl_up_sync(0xFFFFFFFFu, o_inc, d);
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

// `out[r, d] = routed[r, d] + sigmoid(gate_scalar[r]) * shared[r, d]`.
// Grid: ((H/4 + 255)/256, rows, 1), Block: 256.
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

// GPU-side 256-expert prefill MoE grouper (`all_resident == true`, rows up to 4096):
// Eliminates all 40 synchronous D2H route syncs + host HashMap allocs per prefill chunk!
// Builds `work[max_work * 4]` (at `desc + 0`) and `pairs[rows * 8]` (at `desc + pairs_off_u32`),
// zeroing unused tail `work[tot_nw..max_work].np = 0` so `moe_grouped` launches with static grid!
// Grid: (1, 1, 1), Block: 256 (1 thread per expert).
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

// =================================================================================================
// 7. Fused HC Up + Scale-SiLU + Mix-Reduce (`rows <= 8`, FP8 `hc.up [4*H, 256]`)
//    16 lanes x 16B uint4 = full K=256 in ONE 128-bit load, 4 half-warp shuffles, float4 stores!
// =================================================================================================
// Grid (rows=2..8, hc_count=4): (hidden / 8, 1, 1) = 256 blocks, Block: 128 threads (4 warps = 4 streams,
//   Tensor Core mma.sync.m16n8k16.f16 + decode_fp8x2_half2_bits -> 6-8x faster than scalar FP32 FMA!).
// Grid (rows=1 or fallback):    (hidden / 4, 1, 1) = 512 blocks, Block: 64 threads.
extern "C" __global__ void smalltide_qwen4_hc_up_mix_reduce_fp8_f32(
    float* __restrict__ x_mixed,
    __half* __restrict__ x16_out,
    const float* __restrict__ hc_down,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scales,
    const float* __restrict__ h_norm,
    uint32_t rows,
    uint32_t hc_count,
    uint32_t hidden
) {
    uint32_t tid = threadIdx.x;
    float inv_c = 1.0f / static_cast<float>(hc_count);

    // Fast Tensor Core path for speculative verify (`rows = 2..8`, `hc_count == 4`):
    // 1 block owns 8 output dims across all 4 streams (1 warp per stream), 4 KiB bank-conflict-free shared X.
    if (rows >= 2u && rows <= 8u && hc_count == 4u) {
        __shared__ __align__(16) uint16_t s_xh[8][264];
        __shared__ float2 s_sum[4][32];

        uint32_t warp = tid >> 5;   // 0..3 -> stream s
        uint32_t l = tid & 31u;
        uint32_t g = l >> 2;        // 0..7 -> row index for A, dim offset for B
        uint32_t t = l & 3u;        // 0..3 -> k-stripe & output col pair

        uint32_t d0 = blockIdx.x * 8u;
        uint32_t n0l = d0 + g;
        bool okw = (n0l < hidden);
        bool oka = (g < rows);
        const uint8_t* wp = w_fp8 + static_cast<size_t>(okw ? (warp * hidden + n0l) : 0u) * 256u;
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

        // Issue ALL 4 cold DRAM weight loads (entire K=256!) upfront BEFORE computing silu(hc_down)!
        uint4 wv0 = okw ? __ldg(reinterpret_cast<const uint4*>(wp + 0u   + t * 16u)) : zero4;
        uint4 wv1 = okw ? __ldg(reinterpret_cast<const uint4*>(wp + 64u  + t * 16u)) : zero4;
        uint4 wv2 = okw ? __ldg(reinterpret_cast<const uint4*>(wp + 128u + t * 16u)) : zero4;
        uint4 wv3 = okw ? __ldg(reinterpret_cast<const uint4*>(wp + 192u + t * 16u)) : zero4;

        uint32_t total_x = rows * 256u;
        for (uint32_t idx = tid; idx < total_x; idx += 128u) {
            float v = __ldg(hc_down + idx) * inv_c;
            float sv = v / (1.0f + __expf(-v));
            s_xh[idx >> 8][idx & 255u] = __half_as_ushort(__float2half_rn(sv));
        }
        __syncthreads();

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        uint4 wvs[4] = {wv0, wv1, wv2, wv3};
        #pragma unroll
        for (uint32_t ki = 0u; ki < 4u; ++ki) {
            uint4 wv = wvs[ki];
            const uint2* xp = reinterpret_cast<const uint2*>(&s_xh[oka ? g : 0u][ki * 64u + t * 16u]);
            uint2 x0 = oka ? xp[0] : make_uint2(0u, 0u);
            uint2 x1 = oka ? xp[1] : make_uint2(0u, 0u);
            uint2 x2 = oka ? xp[2] : make_uint2(0u, 0u);
            uint2 x3 = oka ? xp[3] : make_uint2(0u, 0u);
            st_mma_m16n8k16_f16(acc0, acc1, acc2, acc3, x0.x, 0u, x0.y, 0u,
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wv.x & 0xFFFFu)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wv.x >> 16)), acc0, acc1, acc2, acc3);
            st_mma_m16n8k16_f16(acc0, acc1, acc2, acc3, x1.x, 0u, x1.y, 0u,
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wv.y & 0xFFFFu)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wv.y >> 16)), acc0, acc1, acc2, acc3);
            st_mma_m16n8k16_f16(acc0, acc1, acc2, acc3, x2.x, 0u, x2.y, 0u,
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wv.z & 0xFFFFu)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wv.z >> 16)), acc0, acc1, acc2, acc3);
            st_mma_m16n8k16_f16(acc0, acc1, acc2, acc3, x3.x, 0u, x3.y, 0u,
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wv.w & 0xFFFFu)),
                decode_fp8x2_half2_bits(static_cast<uint16_t>(wv.w >> 16)), acc0, acc1, acc2, acc3);
        }

        uint32_t c0 = d0 + t * 2u;
        uint32_t c1 = c0 + 1u;
        float v0 = 0.0f, v1 = 0.0f;
        if (oka) {
            size_t sc_base = static_cast<size_t>(warp) * hidden;
            size_t hn_base = (static_cast<size_t>(g) * 4u + warp) * hidden;
            if (c0 < hidden) v0 = sigmoid_f32(acc0 * __ldg(row_scales + sc_base + c0)) * __ldg(h_norm + hn_base + c0);
            if (c1 < hidden) v1 = sigmoid_f32(acc1 * __ldg(row_scales + sc_base + c1)) * __ldg(h_norm + hn_base + c1);
        }
        if (warp > 0u) s_sum[warp][l] = make_float2(v0, v1);
        __syncthreads();
        if (warp == 0u && oka) {
            float2 r1 = s_sum[1][l];
            float2 r2 = s_sum[2][l];
            float2 r3 = s_sum[3][l];
            float* xr = x_mixed + static_cast<size_t>(g) * hidden;
            float xm0 = (v0 + r1.x + r2.x + r3.x) * inv_c;
            float xm1 = (v1 + r1.y + r2.y + r3.y) * inv_c;
            if (c0 < hidden) xr[c0] = xm0;
            if (c1 < hidden) xr[c1] = xm1;
            if (x16_out != nullptr && c1 < hidden) {
                __half2 h2 = __float22half2_rn(make_float2(xm0, xm1));
                *reinterpret_cast<__half2*>(x16_out + static_cast<size_t>(g) * hidden + c0) = h2;
            }
        }
        return;
    }

    uint32_t hw = tid >> 4;    // 0..3 -> 4 contiguous output dims in block
    uint32_t hl = tid & 15u;   // 0..15 -> 16 bytes/lane = 256 bytes = full K!
    uint32_t d0 = blockIdx.x * 4u;
    uint32_t d = d0 + hw;
    if (d >= hidden) return;

    __shared__ __align__(16) float s_x[8][256];
    __shared__ __align__(16) float s_out[8][4];
    uint32_t total_x = rows * 256u;
    for (uint32_t idx = tid; idx < total_x; idx += 64u) {
        float v = __ldg(hc_down + idx) * inv_c;
        s_x[idx >> 8][idx & 255u] = v / (1.0f + __expf(-v));
    }
    __syncthreads();

    if (rows == 1u) {
        const float4* x4 = reinterpret_cast<const float4*>(s_x[0]) + hl * 4u;
        float4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
        float mix0 = 0.0f;
        for (uint32_t s = 0u; s < hc_count; ++s) {
            uint32_t wrow = s * hidden + d;
            uint4 w16 = __ldg(reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(wrow) * 256u) + hl);
            float4 f0 = decode_fp8x4(w16.x);
            float4 f1 = decode_fp8x4(w16.y);
            float4 f2 = decode_fp8x4(w16.z);
            float4 f3 = decode_fp8x4(w16.w);
            float dot = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, fmaf(f0.z, x0.z, f0.w * x0.w)));
            dot = fmaf(f1.x, x1.x, fmaf(f1.y, x1.y, fmaf(f1.z, x1.z, fmaf(f1.w, x1.w, dot))));
            dot = fmaf(f2.x, x2.x, fmaf(f2.y, x2.y, fmaf(f2.z, x2.z, fmaf(f2.w, x2.w, dot))));
            dot = fmaf(f3.x, x3.x, fmaf(f3.y, x3.y, fmaf(f3.z, x3.z, fmaf(f3.w, x3.w, dot))));
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            }
            if (hl == 0u) {
                float u = dot * __ldg(row_scales + wrow);
                float hn = __ldg(h_norm + static_cast<size_t>(s) * hidden + d);
                mix0 = fmaf(sigmoid_f32(u), hn, mix0);
            }
        }
        if (hl == 0u) s_out[0][hw] = mix0 * inv_c;
        __syncthreads();
        if (tid == 0u) {
            float4 fv = *reinterpret_cast<const float4*>(s_out[0]);
            *reinterpret_cast<float4*>(x_mixed + d0) = fv;
            if (x16_out != nullptr) {
                __half2 h0 = __float22half2_rn(make_float2(fv.x, fv.y));
                __half2 h1 = __float22half2_rn(make_float2(fv.z, fv.w));
                *reinterpret_cast<uint2*>(x16_out + d0) = make_uint2(
                    *reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
            }
        }
        return;
    }

    float mix[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (uint32_t s = 0u; s < hc_count; ++s) {
        uint32_t wrow = s * hidden + d;
        uint4 w16 = __ldg(reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(wrow) * 256u) + hl);
        float4 f0 = decode_fp8x4(w16.x);
        float4 f1 = decode_fp8x4(w16.y);
        float4 f2 = decode_fp8x4(w16.z);
        float4 f3 = decode_fp8x4(w16.w);
        float sc_w = __ldg(row_scales + wrow);

        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            if (r < rows) {
                const float4* x4 = reinterpret_cast<const float4*>(s_x[r]) + hl * 4u;
                float4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
                float dot = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, fmaf(f0.z, x0.z, f0.w * x0.w)));
                dot = fmaf(f1.x, x1.x, fmaf(f1.y, x1.y, fmaf(f1.z, x1.z, fmaf(f1.w, x1.w, dot))));
                dot = fmaf(f2.x, x2.x, fmaf(f2.y, x2.y, fmaf(f2.z, x2.z, fmaf(f2.w, x2.w, dot))));
                dot = fmaf(f3.x, x3.x, fmaf(f3.y, x3.y, fmaf(f3.z, x3.z, fmaf(f3.w, x3.w, dot))));
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                }
                if (hl == 0u) {
                    float hn = __ldg(h_norm + (static_cast<size_t>(r) * hc_count + s) * hidden + d);
                    mix[r] = fmaf(sigmoid_f32(dot * sc_w), hn, mix[r]);
                }
            }
        }
    }

    if (hl == 0u) {
        for (uint32_t r = 0u; r < rows; ++r) {
            s_out[r][hw] = mix[r] * inv_c;
        }
    }
    __syncthreads();
    if (tid < rows) {
        float4 fv = *reinterpret_cast<const float4*>(s_out[tid]);
        *reinterpret_cast<float4*>(x_mixed + static_cast<size_t>(tid) * hidden + d0) = fv;
        if (x16_out != nullptr) {
            __half2 h0 = __float22half2_rn(make_float2(fv.x, fv.y));
            __half2 h1 = __float22half2_rn(make_float2(fv.z, fv.w));
            *reinterpret_cast<uint2*>(x16_out + static_cast<size_t>(tid) * hidden + d0) = make_uint2(
                *reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
        }
    }
}

__device__ __forceinline__ float qwen4_wave32_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ void qwen4_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
}

__device__ __forceinline__ void qwen4_ldmatrix_x2_trans(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr)
    );
}

// =================================================================================================
// 8. Tensor Core WMMA FlashAttention for QSA Prefill (32-Key Tile + ldmatrix.trans + Warp Softmax)
//    Loads 32 K/V vectors coalesced with uint2 stores, runs 128-thread parallel warp-shuffle softmax
//    across all 8 Q heads, and executes 16x8x16 Tensor Core MMAs with hardware ldmatrix.trans!
// =================================================================================================
// Grid: (n_kv_heads=2, rows, 1), Block: 128 threads (4 warps).
extern "C" __global__ void smalltide_qwen4_qsa_attn_prefill_wmma(
    float* __restrict__ out,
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
    uint32_t budget_groups
) {
    uint32_t kvh = blockIdx.x;
    uint32_t r = blockIdx.y;
    if (kvh >= n_kv_heads || r >= rows) return;

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;  // 0..3 -> owns dims [warp*64 .. warp*64 + 64)
    uint32_t lane = tid & 31u;
    uint32_t g = lane >> 2;    // 0..7
    uint32_t t = lane & 3u;    // 0..3
    uint32_t qh0 = kvh * 8u;

    uint32_t pos = pos0 + r;
    uint32_t complete_groups = (pos + 1u) >> 2;
    bool is_sparse = (topk_groups != nullptr) && (complete_groups > budget_groups);
    uint32_t tail_start = complete_groups << 2;
    uint32_t tail_len = (pos + 1u) - tail_start;
    uint32_t n_keys = is_sparse ? (budget_groups * 4u + tail_len) : (pos + 1u);
    const uint32_t* tg_row = is_sparse ? (topk_groups + static_cast<size_t>(r) * budget_groups) : nullptr;
    uint32_t sparse_main = budget_groups * 4u;

    __shared__ __align__(16) __half s_q[8][264];      // 4.2 KB (16B aligned, bank-conflict free)
    __shared__ __align__(16) __half s_k[32][264];     // 16.5 KB (coalesced uint2 stores)
    __shared__ __align__(16) __half s_v[32][264];     // 16.5 KB (coalesced uint2 stores + ldmatrix.trans!)
    __shared__ __align__(16) float  s_sw[4][32][8];   // 4.0 KB
    __shared__ __align__(16) __half s_p[8][40];       // 0.6 KB (padded stride 40)
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_alpha[8];

    // Load all 8 Q heads [8, 256] into s_q as FP16 (pre-scaled by 1/sqrt(256) = 0.0625f).
    const float* q_base = q + (static_cast<size_t>(r) * n_q_heads + qh0) * 256u;
    for (uint32_t idx = tid; idx < 8u * 64u; idx += 128u) {
        uint32_t hq = idx >> 6;
        uint32_t d4 = idx & 63u;
        float4 qv = reinterpret_cast<const float4*>(q_base + static_cast<size_t>(hq) * 256u)[d4];
        half2 h0 = __floats2half2_rn(qv.x * 0.0625f, qv.y * 0.0625f);
        half2 h1 = __floats2half2_rn(qv.z * 0.0625f, qv.w * 0.0625f);
        reinterpret_cast<uint2*>(s_q[hq])[d4] = make_uint2(
            *reinterpret_cast<const uint32_t*>(&h0),
            *reinterpret_cast<const uint32_t*>(&h1)
        );
    }
    if (tid < 8u) {
        s_m[tid] = -1e30f;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    // Output accumulators in registers: warp owns 4 tiles of 16 dims x 8 Q heads = 64 dims!
    float o[4][4];
    #pragma unroll
    for (uint32_t dt = 0u; dt < 4u; ++dt) {
        o[dt][0] = 0.0f; o[dt][1] = 0.0f; o[dt][2] = 0.0f; o[dt][3] = 0.0f;
    }

    uint32_t d0 = warp * 64u;
    uint32_t kj = tid >> 2;      // 0..31 (1 key per 4 threads)
    uint32_t kblk = tid & 3u;    // 0..3 -> 64 dims/thread (4 uint4s of K + 4 uint4s of V)

    for (uint32_t k0 = 0u; k0 < n_keys; k0 += 32u) {
        uint32_t tlen = min(32u, n_keys - k0);

        // Cooperatively decode 32 K and 32 V vectors with 100% coalesced uint2 stores!
        uint2* kd = reinterpret_cast<uint2*>(s_k[kj] + kblk * 64u);
        uint2* vd = reinterpret_cast<uint2*>(s_v[kj] + kblk * 64u);
        if (kj < tlen) {
            uint32_t ki = k0 + kj;
            uint32_t kv_pos = is_sparse
                ? ((ki < sparse_main) ? ((tg_row[ki >> 2] << 2) | (ki & 3u)) : (tail_start + (ki - sparse_main)))
                : ki;
            uint32_t phys_pos = page_table[kv_pos / QWEN4_KV_PAGE_POS] * QWEN4_KV_PAGE_POS + (kv_pos % QWEN4_KV_PAGE_POS);
            size_t head_slot = static_cast<size_t>(phys_pos) * n_kv_heads + kvh;
            half2 hksc = __float2half2_rn(__ldg(k_scales + head_slot));
            half2 hvsc = __float2half2_rn(__ldg(v_scales + head_slot));

            const uint4* kp = reinterpret_cast<const uint4*>(k_cache + head_slot * 256u + kblk * 64u);
            const uint4* vp = reinterpret_cast<const uint4*>(v_cache + head_slot * 256u + kblk * 64u);
            #pragma unroll
            for (uint32_t q4 = 0u; q4 < 4u; ++q4) {
                uint4 kr = __ldg(kp + q4);
                uint4 vr = __ldg(vp + q4);
                uint32_t kw[4] = { kr.x, kr.y, kr.z, kr.w };
                uint32_t vw[4] = { vr.x, vr.y, vr.z, vr.w };
                #pragma unroll
                for (uint32_t u = 0u; u < 4u; ++u) {
                    half2 k0h = __hmul2(decode_fp8x2_half2(static_cast<uint16_t>(kw[u] & 0xFFFFu)), hksc);
                    half2 k1h = __hmul2(decode_fp8x2_half2(static_cast<uint16_t>(kw[u] >> 16)), hksc);
                    kd[q4 * 4u + u] = make_uint2(*reinterpret_cast<const uint32_t*>(&k0h), *reinterpret_cast<const uint32_t*>(&k1h));

                    half2 v0h = __hmul2(decode_fp8x2_half2(static_cast<uint16_t>(vw[u] & 0xFFFFu)), hvsc);
                    half2 v1h = __hmul2(decode_fp8x2_half2(static_cast<uint16_t>(vw[u] >> 16)), hvsc);
                    vd[q4 * 4u + u] = make_uint2(*reinterpret_cast<const uint32_t*>(&v0h), *reinterpret_cast<const uint32_t*>(&v1h));
                }
            }
        } else {
            uint2 z2 = make_uint2(0u, 0u);
            #pragma unroll
            for (uint32_t u = 0u; u < 16u; ++u) {
                kd[u] = z2;
                vd[u] = z2;
            }
        }
        __syncthreads();

        // 1. QK^T: warp computes partial [32 keys, 8 Q heads] over its 64-dim slice (2x4 = 8 MMAs!).
        #pragma unroll
        for (uint32_t kt = 0u; kt < 2u; ++kt) {
            uint32_t kb = kt * 16u;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                uint32_t dk = d0 + ks * 16u;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_k[kb + g][dk + 2u * t]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_k[kb + g + 8u][dk + 2u * t]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_k[kb + g][dk + 8u + 2u * t]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_k[kb + g + 8u][dk + 8u + 2u * t]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_q[g][dk + 2u * t]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_q[g][dk + 8u + 2u * t]);
                st_mma_m16n8k16_f16(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1, s0, s1, s2, s3);
            }
            s_sw[warp][kb + g][2u * t + 0u] = s0;
            s_sw[warp][kb + g][2u * t + 1u] = s1;
            s_sw[warp][kb + g + 8u][2u * t + 0u] = s2;
            s_sw[warp][kb + g + 8u][2u * t + 1u] = s3;
        }
        __syncthreads();

        // 2. Parallel 128-thread online softmax: each warp handles 2 Q heads across all 32 keys!
        #pragma unroll
        for (uint32_t u = 0u; u < 2u; ++u) {
            uint32_t hq = warp * 2u + u;
            float sc = (lane < tlen)
                ? (s_sw[0][lane][hq] + s_sw[1][lane][hq] + s_sw[2][lane][hq] + s_sw[3][lane][hq])
                : -1e30f;
            float m_tile = qwen4_wave32_max(sc);
            float m_old = s_m[hq];
            float m_new = fmaxf(m_old, m_tile);
            float pj = (lane < tlen) ? __expf(sc - m_new) : 0.0f;
            float l_add = wave32_sum(pj);
            s_p[hq][lane] = __float2half_rn(pj);
            if (lane == 0u) {
                float al = __expf(m_old - m_new);
                s_alpha[hq] = al;
                s_m[hq] = m_new;
                s_l[hq] = s_l[hq] * al + l_add;
            }
        }
        __syncthreads();

        // 3. PV: rescale O once per 32 keys, then run 2x4 = 8 MMAs via hardware ldmatrix.trans!
        float al0 = s_alpha[2u * t + 0u];
        float al1 = s_alpha[2u * t + 1u];
        #pragma unroll
        for (uint32_t dt = 0u; dt < 4u; ++dt) {
            o[dt][0] *= al0; o[dt][1] *= al1; o[dt][2] *= al0; o[dt][3] *= al1;
        }
        #pragma unroll
        for (uint32_t kt = 0u; kt < 2u; ++kt) {
            uint32_t kb = kt * 16u;
            uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&s_p[g][kb + 2u * t]);
            uint32_t pb1 = *reinterpret_cast<const uint32_t*>(&s_p[g][kb + 8u + 2u * t]);
            uint32_t lk = kb + ((lane & 16u) >> 1) + (lane & 7u);
            #pragma unroll
            for (uint32_t dt = 0u; dt < 4u; ++dt) {
                uint32_t ld = d0 + dt * 16u + (lane & 8u);
                uint32_t va0, va1, va2, va3;
                qwen4_ldmatrix_x4_trans(va0, va1, va2, va3, &s_v[lk][ld]);
                st_mma_m16n8k16_f16(
                    o[dt][0], o[dt][1], o[dt][2], o[dt][3],
                    va0, va1, va2, va3, pb0, pb1,
                    o[dt][0], o[dt][1], o[dt][2], o[dt][3]
                );
            }
        }
        __syncthreads();
    }

    // Epilogue: normalize by 1/l and multiply by sigmoid(gate)!
    float inv0 = (s_l[2u * t + 0u] > 0.0f) ? (1.0f / s_l[2u * t + 0u]) : 0.0f;
    float inv1 = (s_l[2u * t + 1u] > 0.0f) ? (1.0f / s_l[2u * t + 1u]) : 0.0f;
    size_t hq_base0 = (static_cast<size_t>(r) * n_q_heads + qh0 + 2u * t + 0u) * 256u;
    size_t hq_base1 = (static_cast<size_t>(r) * n_q_heads + qh0 + 2u * t + 1u) * 256u;
    #pragma unroll
    for (uint32_t dt = 0u; dt < 4u; ++dt) {
        uint32_t row0 = d0 + dt * 16u + g;
        uint32_t row1 = row0 + 8u;
        out[hq_base0 + row0] = o[dt][0] * inv0 * sigmoid_f32(gate[hq_base0 + row0]);
        out[hq_base1 + row0] = o[dt][1] * inv1 * sigmoid_f32(gate[hq_base1 + row0]);
        out[hq_base0 + row1] = o[dt][2] * inv0 * sigmoid_f32(gate[hq_base0 + row1]);
        out[hq_base1 + row1] = o[dt][3] * inv1 * sigmoid_f32(gate[hq_base1 + row1]);
    }
}

// =================================================================================================
// 9. WY-Chunked Tensor Core Gated DeltaNet (BT = 32) for Chunked Prefill (`rows >= 64`)
//    Cuts sequential steps by 32x AND runs inter/intra-chunk projections on Tensor Cores!
// =================================================================================================

// Pass 1: 100% parallel across all (num_v_heads=32, num_chunks) blocks!
// Normalizes Q & K, computes chunk inclusive cumsum `gc`, solves FP32 `T = (I + tril(A))^{-1}`,
// and outputs `W [rows, 32, 128]`, `U [rows, 32, 128]`, `Q_norm [rows, 16, 128]`, `K_norm [rows, 16, 128]`,
// and `gc_out [rows, 32]`.
// Grid: (num_v_heads=32, (rows + 31)/32, 1), Block: 128 (4 warps).
extern "C" __global__ void smalltide_qwen4_gdn_chunk_wy_f32(
    float* __restrict__ w_out,
    float* __restrict__ u_out,
    float* __restrict__ q_norm_out,
    float* __restrict__ k_norm_out,
    float* __restrict__ gc_out,
    const float* __restrict__ qkv_conv,
    const float* __restrict__ beta,
    const float* __restrict__ g,
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    uint32_t rows
) {
    uint32_t hv = blockIdx.x;
    uint32_t ch = blockIdx.y;
    uint32_t t0 = ch * 32u;
    if (hv >= num_v_heads || t0 >= rows) return;
    uint32_t clen = min(32u, rows - t0);

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t group_sz = num_v_heads / num_k_heads;
    uint32_t hk = hv / group_sz;
    bool write_qk = (hv % group_sz) == 0u;

    const uint32_t key_dim = num_k_heads * 128u;
    const uint32_t val_dim = num_v_heads * 128u;
    const uint32_t qkv_stride = 2u * key_dim + val_dim;
    const float inv_sqrt_d = 0.08838834764831845f;

    __shared__ __align__(16) float s_k[32][132]; // 16-byte aligned padded -> bank-conflict free
    __shared__ __align__(16) float s_a[32][33];  // padded -> bank-conflict free
    __shared__ __align__(16) float s_t[32][33];  // padded -> bank-conflict free
    __shared__ float s_gc[32];
    __shared__ float s_beta[32];

    // 1. Load & L2-normalize K (into s_k & k_norm_out) and Q (into q_norm_out).
    for (uint32_t t = warp; t < clen; t += 4u) {
        const float* rp = qkv_conv + static_cast<size_t>(t0 + t) * qkv_stride;
        float4 kv = reinterpret_cast<const float4*>(rp + key_dim + static_cast<size_t>(hk) * 128u)[lane];
        float ksq = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w)));
        float kinv = rsqrtf(wave32_sum(ksq) + 1e-6f);
        kv.x *= kinv; kv.y *= kinv; kv.z *= kinv; kv.w *= kinv;
        reinterpret_cast<float4*>(s_k[t])[lane] = kv;
        if (write_qk) {
            reinterpret_cast<float4*>(k_norm_out + (static_cast<size_t>(t0 + t) * num_k_heads + hk) * 128u)[lane] = kv;
            float4 qv = reinterpret_cast<const float4*>(rp + static_cast<size_t>(hk) * 128u)[lane];
            float qsq = fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w)));
            float qinv = rsqrtf(wave32_sum(qsq) + 1e-6f) * inv_sqrt_d;
            qv.x *= qinv; qv.y *= qinv; qv.z *= qinv; qv.w *= qinv;
            reinterpret_cast<float4*>(q_norm_out + (static_cast<size_t>(t0 + t) * num_k_heads + hk) * 128u)[lane] = qv;
        }
    }
    if (tid < clen) {
        s_beta[tid] = beta[static_cast<size_t>(t0 + tid) * num_v_heads + hv];
        s_gc[tid] = g[static_cast<size_t>(t0 + tid) * num_v_heads + hv];
    }
    __syncthreads();

    if (tid == 0u) {
        float acc = 0.0f;
        for (uint32_t i = 0u; i < clen; ++i) {
            acc += s_gc[i];
            s_gc[i] = acc;
            gc_out[static_cast<size_t>(t0 + i) * num_v_heads + hv] = acc;
        }
    }
    __syncthreads();

    // 2. Build strictly lower-triangular A[i, j] = beta[i] * exp(gc[i] - gc[j]) * dot(K[i], K[j]).
    for (uint32_t i = warp; i < clen; i += 4u) {
        float4 ki = reinterpret_cast<const float4*>(s_k[i])[lane];
        float bi = s_beta[i];
        float gci = s_gc[i];
        for (uint32_t j = 0u; j < i; ++j) {
            float4 kj = reinterpret_cast<const float4*>(s_k[j])[lane];
            float dot = wave32_sum(fmaf(ki.x, kj.x, fmaf(ki.y, kj.y, fmaf(ki.z, kj.z, ki.w * kj.w))));
            if (lane == 0u) {
                s_a[i][j] = bi * __expf(gci - s_gc[j]) * dot;
            }
        }
    }
    __syncthreads();

    // 3. Exact FP32 forward substitution: T = (I + A)^{-1} (32 threads = 32 columns, zero race!).
    if (tid < clen) {
        uint32_t j = tid;
        s_t[j][j] = 1.0f;
        for (uint32_t i = j + 1u; i < clen; ++i) {
            float sum = 0.0f;
            for (uint32_t m = j; m < i; ++m) {
                sum = fmaf(s_a[i][m], s_t[m][j], sum);
            }
            s_t[i][j] = -sum;
        }
    }
    __syncthreads();

    // 4. Tensor Core W = T * (beta * exp(gc) * K) and U = T * (beta * V) via m16n8k16 + ldmatrix.trans!
    //    Replaces 64-reg-spilling scalar 1056-FMA loop with 32 Tensor Core MMAs per warp!
    __shared__ __align__(16) __half s_t16[32][40];   // 2.5 KB (padded stride 40, 16B aligned)
    __shared__ __align__(16) __half s_rhs[32][136];  // 8.7 KB (padded stride 136, 16B aligned)
    __shared__ float s_wsc[32];
    if (tid < clen) s_wsc[tid] = s_beta[tid] * __expf(s_gc[tid]);
    for (uint32_t idx = tid; idx < 32u * 32u; idx += 128u) {
        uint32_t i = idx >> 5, j = idx & 31u;
        s_t16[i][j] = (i < clen && j <= i) ? __float2half_rn(s_t[i][j]) : __float2half_rn(0.0f);
    }
    __syncthreads();

    uint32_t g_l = lane >> 2;  // 0..7
    uint32_t t_l = lane & 3u;  // 0..3
    uint32_t wm = warp >> 1;   // 0..1 -> rows 0..15 or 16..31
    uint32_t wn = warp & 1u;   // 0..1 -> dims 0..63 or 64..127
    uint32_t m0 = wm * 16u;
    uint32_t d_start = wn * 64u;

    // 4a. W = T * KW
    for (uint32_t idx = tid; idx < 32u * 32u; idx += 128u) {
        uint32_t j = idx >> 5, k4 = idx & 31u;
        uint2 z2 = make_uint2(0u, 0u);
        if (j < clen) {
            float sc = s_wsc[j];
            float4 kv = reinterpret_cast<const float4*>(s_k[j])[k4];
            half2 h0 = __floats2half2_rn(kv.x * sc, kv.y * sc);
            half2 h1 = __floats2half2_rn(kv.z * sc, kv.w * sc);
            z2 = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
        }
        reinterpret_cast<uint2*>(s_rhs[j])[k4] = z2;
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t nt = 0u; nt < 8u; ++nt) {
        uint32_t d_base = d_start + nt * 8u;
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        #pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            uint32_t kb = ks * 16u;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_t16[m0 + g_l][kb + 2u * t_l]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_t16[m0 + g_l + 8u][kb + 2u * t_l]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_t16[m0 + g_l][kb + 8u + 2u * t_l]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_t16[m0 + g_l + 8u][kb + 8u + 2u * t_l]);
            uint32_t b0, b1;
            qwen4_ldmatrix_x2_trans(b0, b1, &s_rhs[kb + (lane & 15u)][d_base]);
            st_mma_m16n8k16_f16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
        }
        uint32_t r0 = m0 + g_l, r1 = r0 + 8u, dc0 = d_base + 2u * t_l, dc1 = dc0 + 1u;
        if (r0 < clen) {
            size_t ob0 = (static_cast<size_t>(t0 + r0) * num_v_heads + hv) * 128u;
            w_out[ob0 + dc0] = c0; w_out[ob0 + dc1] = c1;
        }
        if (r1 < clen) {
            size_t ob1 = (static_cast<size_t>(t0 + r1) * num_v_heads + hv) * 128u;
            w_out[ob1 + dc0] = c2; w_out[ob1 + dc1] = c3;
        }
    }
    __syncthreads();

    // 4b. U = T * UV
    for (uint32_t idx = tid; idx < 32u * 32u; idx += 128u) {
        uint32_t j = idx >> 5, k4 = idx & 31u;
        uint2 z2 = make_uint2(0u, 0u);
        if (j < clen) {
            float bj = s_beta[j];
            const float* rp = qkv_conv + static_cast<size_t>(t0 + j) * qkv_stride;
            float4 vv = reinterpret_cast<const float4*>(rp + 2u * key_dim + static_cast<size_t>(hv) * 128u)[k4];
            half2 h0 = __floats2half2_rn(vv.x * bj, vv.y * bj);
            half2 h1 = __floats2half2_rn(vv.z * bj, vv.w * bj);
            z2 = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
        }
        reinterpret_cast<uint2*>(s_rhs[j])[k4] = z2;
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t nt = 0u; nt < 8u; ++nt) {
        uint32_t d_base = d_start + nt * 8u;
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        #pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            uint32_t kb = ks * 16u;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_t16[m0 + g_l][kb + 2u * t_l]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_t16[m0 + g_l + 8u][kb + 2u * t_l]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_t16[m0 + g_l][kb + 8u + 2u * t_l]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_t16[m0 + g_l + 8u][kb + 8u + 2u * t_l]);
            uint32_t b0, b1;
            qwen4_ldmatrix_x2_trans(b0, b1, &s_rhs[kb + (lane & 15u)][d_base]);
            st_mma_m16n8k16_f16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
        }
        uint32_t r0 = m0 + g_l, r1 = r0 + 8u, dc0 = d_base + 2u * t_l, dc1 = dc0 + 1u;
        if (r0 < clen) {
            size_t ob0 = (static_cast<size_t>(t0 + r0) * num_v_heads + hv) * 128u;
            u_out[ob0 + dc0] = c0; u_out[ob0 + dc1] = c1;
        }
        if (r1 < clen) {
            size_t ob1 = (static_cast<size_t>(t0 + r1) * num_v_heads + hv) * 128u;
            u_out[ob1 + dc0] = c2; u_out[ob1 + dc1] = c3;
        }
    }
}

// Pass 2: 512-Block Cross-Chunk Tensor Core GDN Recurrence (8 v-cols/block -> 2.72 full waves on 188 SMs!).
// Bank-conflict-free SMEM, precomputed s_kdec[32], and hardware ldmatrix.trans eliminating explicit K transpose!
// Grid: (num_v_heads=32, 16, 1) = 512 blocks, Block: 128 (4 warps).
extern "C" __global__ void smalltide_qwen4_gdn_chunk_recur_f32(
    float* __restrict__ out,
    float* __restrict__ state_out,
    const float* __restrict__ state_in,
    const float* __restrict__ w_in,
    const float* __restrict__ u_in,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ gc_in,
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    uint32_t rows
) {
    uint32_t hv = blockIdx.x;
    uint32_t v_blk = blockIdx.y; // 0..15 -> 8 v-cols [v0..v0+8)
    if (hv >= num_v_heads) return;

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t g = lane >> 2; // 0..7
    uint32_t t = lane & 3u; // 0..3
    uint32_t v0 = v_blk * 8u;
    uint32_t hk = hv / (num_v_heads / num_k_heads);

    __shared__ __align__(16) float  s_S[8][132];        // 4.2 KB FP32 state (padded -> bank-conflict free)
    __shared__ __align__(16) __half s_Sf16[8][136];     // 2.2 KB FP16 copy (16B aligned, bank-conflict free)
    __shared__ __align__(16) __half s_buf0[32][136];    // 8.7 KB (W -> Q)
    __shared__ __align__(16) __half s_buf1[32][136];    // 8.7 KB (K -> K_dec in-place!)
    __shared__ __align__(16) __half s_vnew_t[8][40];    // 0.6 KB (padded stride 40)
    __shared__ __align__(16) __half s_qk[32][40];       // 2.5 KB (padded stride 40)
    __shared__ __align__(16) float  s_red[2][16][10];   // 1.3 KB (2-warp split-K reduce for Steps 1 & 2)
    __shared__ float s_gc[32];
    __shared__ float s_kdec[32];

    // Load S[hv, v0..v0+8, 0..128] into s_S.
    size_t s_head_base = static_cast<size_t>(hv) * 128u * 32u;
    const float4* sin4 = reinterpret_cast<const float4*>(state_in) + s_head_base;
    for (uint32_t idx = tid; idx < 8u * 32u; idx += 128u) {
        uint32_t vr = idx >> 5, k4 = idx & 31u;
        reinterpret_cast<float4*>(s_S[vr])[k4] = sin4[static_cast<size_t>(v0 + vr) * 32u + k4];
    }
    __syncthreads();

    uint32_t n_chunks = (rows + 31u) >> 5;
    uint32_t wm = warp & 1u;   // 0..1 (rows 0..15 or 16..31) for split-K Steps 1 & 2
    uint32_t wk = warp >> 1;   // 0..1 (k = 0..63 or 64..127) for split-K Steps 1 & 2
    uint32_t qm = warp >> 1;   // 0..1 for Step 3 QK
    uint32_t qn = warp & 1u;   // 0..1 for Step 3 QK

    for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
        uint32_t t0 = ch * 32u;
        uint32_t clen = min(32u, rows - t0);

        if (tid < clen) s_gc[tid] = gc_in[static_cast<size_t>(t0 + tid) * num_v_heads + hv];

        // Convert s_S -> s_Sf16 AND load W[clen, 128] -> s_buf0 (FP16).
        for (uint32_t idx = tid; idx < 8u * 32u; idx += 128u) {
            uint32_t vr = idx >> 5, k4 = idx & 31u;
            float4 sv = reinterpret_cast<const float4*>(s_S[vr])[k4];
            half2 h0 = __floats2half2_rn(sv.x, sv.y), h1 = __floats2half2_rn(sv.z, sv.w);
            reinterpret_cast<uint2*>(s_Sf16[vr])[k4] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
        }
        for (uint32_t idx = tid; idx < 32u * 32u; idx += 128u) {
            uint32_t tr = idx >> 5, k4 = idx & 31u;
            uint2 z2 = make_uint2(0u, 0u);
            if (tr < clen) {
                const float4* wp = reinterpret_cast<const float4*>(w_in + (static_cast<size_t>(t0 + tr) * num_v_heads + hv) * 128u);
                float4 wv = wp[k4];
                half2 h0 = __floats2half2_rn(wv.x, wv.y), h1 = __floats2half2_rn(wv.z, wv.w);
                z2 = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
            }
            reinterpret_cast<uint2*>(s_buf0[tr])[k4] = z2;
        }
        __syncthreads();

        // 1. V_new[32, 8] = U[32, 8] - W[32, 128] * S[8, 128]^T (4 warps = 2 M-tiles x 2 K-splits of 64!).
        {
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            uint32_t m0 = wm * 16u;
            uint32_t dk0 = wk * 64u;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                uint32_t dk = dk0 + ks * 16u;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_buf0[m0 + g][dk + 2u * t]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_buf0[m0 + g + 8u][dk + 2u * t]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_buf0[m0 + g][dk + 8u + 2u * t]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_buf0[m0 + g + 8u][dk + 8u + 2u * t]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_Sf16[g][dk + 2u * t]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_Sf16[g][dk + 8u + 2u * t]);
                st_mma_m16n8k16_f16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
            }
            if (wk == 1u) {
                s_red[wm][g][2u * t + 0u] = c0;
                s_red[wm][g][2u * t + 1u] = c1;
                s_red[wm][g + 8u][2u * t + 0u] = c2;
                s_red[wm][g + 8u][2u * t + 1u] = c3;
            }
            __syncthreads();
            if (wk == 0u) {
                c0 += s_red[wm][g][2u * t + 0u];
                c1 += s_red[wm][g][2u * t + 1u];
                c2 += s_red[wm][g + 8u][2u * t + 0u];
                c3 += s_red[wm][g + 8u][2u * t + 1u];
                uint32_t r0 = m0 + g, r1 = r0 + 8u, vc0 = 2u * t, vc1 = vc0 + 1u;
                if (r0 < clen) {
                    size_t ub0 = (static_cast<size_t>(t0 + r0) * num_v_heads + hv) * 128u + v0;
                    s_vnew_t[vc0][r0] = __float2half_rn(u_in[ub0 + vc0] - c0);
                    s_vnew_t[vc1][r0] = __float2half_rn(u_in[ub0 + vc1] - c1);
                } else {
                    s_vnew_t[vc0][r0] = __float2half_rn(0.0f);
                    s_vnew_t[vc1][r0] = __float2half_rn(0.0f);
                }
                if (r1 < clen) {
                    size_t ub1 = (static_cast<size_t>(t0 + r1) * num_v_heads + hv) * 128u + v0;
                    s_vnew_t[vc0][r1] = __float2half_rn(u_in[ub1 + vc0] - c2);
                    s_vnew_t[vc1][r1] = __float2half_rn(u_in[ub1 + vc1] - c3);
                } else {
                    s_vnew_t[vc0][r1] = __float2half_rn(0.0f);
                    s_vnew_t[vc1][r1] = __float2half_rn(0.0f);
                }
            }
        }
        __syncthreads();

        // Load Q[clen, 128] -> s_buf0 and K[clen, 128] -> s_buf1 (FP16).
        for (uint32_t idx = tid; idx < 32u * 32u; idx += 128u) {
            uint32_t tr = idx >> 5, k4 = idx & 31u;
            uint2 q2 = make_uint2(0u, 0u), k2 = make_uint2(0u, 0u);
            if (tr < clen) {
                size_t qk_off = (static_cast<size_t>(t0 + tr) * num_k_heads + hk) * 128u;
                float4 qv = reinterpret_cast<const float4*>(q_norm + qk_off)[k4];
                float4 kv = reinterpret_cast<const float4*>(k_norm + qk_off)[k4];
                half2 qh0 = __floats2half2_rn(qv.x, qv.y), qh1 = __floats2half2_rn(qv.z, qv.w);
                half2 kh0 = __floats2half2_rn(kv.x, kv.y), kh1 = __floats2half2_rn(kv.z, kv.w);
                q2 = make_uint2(*reinterpret_cast<const uint32_t*>(&qh0), *reinterpret_cast<const uint32_t*>(&qh1));
                k2 = make_uint2(*reinterpret_cast<const uint32_t*>(&kh0), *reinterpret_cast<const uint32_t*>(&kh1));
            }
            reinterpret_cast<uint2*>(s_buf0[tr])[k4] = q2;
            reinterpret_cast<uint2*>(s_buf1[tr])[k4] = k2;
        }
        float gc_last = s_gc[clen - 1u];
        if (tid < clen) s_kdec[tid] = __expf(gc_last - s_gc[tid]);
        __syncthreads();

        // 2. O_inter[32, 8] = exp(gc_i) * (Q[32, 128] * S[8, 128]^T) (4 warps = 2 M-tiles x 2 K-splits!).
        float oi0 = 0.0f, oi1 = 0.0f, oi2 = 0.0f, oi3 = 0.0f;
        {
            uint32_t m0 = wm * 16u;
            uint32_t dk0 = wk * 64u;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                uint32_t dk = dk0 + ks * 16u;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_buf0[m0 + g][dk + 2u * t]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_buf0[m0 + g + 8u][dk + 2u * t]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_buf0[m0 + g][dk + 8u + 2u * t]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_buf0[m0 + g + 8u][dk + 8u + 2u * t]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_Sf16[g][dk + 2u * t]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_Sf16[g][dk + 8u + 2u * t]);
                st_mma_m16n8k16_f16(oi0, oi1, oi2, oi3, a0, a1, a2, a3, b0, b1, oi0, oi1, oi2, oi3);
            }
            if (wk == 1u) {
                s_red[wm][g][2u * t + 0u] = oi0;
                s_red[wm][g][2u * t + 1u] = oi1;
                s_red[wm][g + 8u][2u * t + 0u] = oi2;
                s_red[wm][g + 8u][2u * t + 1u] = oi3;
            }
            __syncthreads();
            if (wk == 0u) {
                oi0 += s_red[wm][g][2u * t + 0u];
                oi1 += s_red[wm][g][2u * t + 1u];
                oi2 += s_red[wm][g + 8u][2u * t + 0u];
                oi3 += s_red[wm][g + 8u][2u * t + 1u];
                uint32_t r0 = m0 + g, r1 = r0 + 8u;
                float d0 = (r0 < clen) ? __expf(s_gc[r0]) : 0.0f;
                float d1 = (r1 < clen) ? __expf(s_gc[r1]) : 0.0f;
                oi0 *= d0; oi1 *= d0; oi2 *= d1; oi3 *= d1;
            }
        }

        // 3. QK[32, 32] = tril(Q * K^T * exp(gc_i - gc_j)) -> s_qk[32][40] (FP16) (4 warps x 2 N-tiles of 8!).
        {
            uint32_t m0 = qm * 16u;
            #pragma unroll
            for (uint32_t nt = 0u; nt < 2u; ++nt) {
                uint32_t n0 = (qn * 2u + nt) * 8u;
                float qk0 = 0.0f, qk1 = 0.0f, qk2 = 0.0f, qk3 = 0.0f;
                #pragma unroll
                for (uint32_t ks = 0u; ks < 8u; ++ks) {
                    uint32_t dk = ks * 16u;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_buf0[m0 + g][dk + 2u * t]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_buf0[m0 + g + 8u][dk + 2u * t]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_buf0[m0 + g][dk + 8u + 2u * t]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_buf0[m0 + g + 8u][dk + 8u + 2u * t]);
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_buf1[n0 + g][dk + 2u * t]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_buf1[n0 + g][dk + 8u + 2u * t]);
                    st_mma_m16n8k16_f16(qk0, qk1, qk2, qk3, a0, a1, a2, a3, b0, b1, qk0, qk1, qk2, qk3);
                }
                uint32_t r0 = m0 + g, r1 = r0 + 8u, c0 = n0 + 2u * t, c1 = c0 + 1u;
                s_qk[r0][c0] = (r0 < clen && c0 <= r0) ? __float2half_rn(qk0 * __expf(s_gc[r0] - s_gc[c0])) : __float2half_rn(0.0f);
                s_qk[r0][c1] = (r0 < clen && c1 <= r0) ? __float2half_rn(qk1 * __expf(s_gc[r0] - s_gc[c1])) : __float2half_rn(0.0f);
                s_qk[r1][c0] = (r1 < clen && c0 <= r1) ? __float2half_rn(qk2 * __expf(s_gc[r1] - s_gc[c0])) : __float2half_rn(0.0f);
                s_qk[r1][c1] = (r1 < clen && c1 <= r1) ? __float2half_rn(qk3 * __expf(s_gc[r1] - s_gc[c1])) : __float2half_rn(0.0f);
            }
        }
        __syncthreads();

        // 4. O = O_inter + s_qk[32, 32] * V_new[32, 8] (warps 0 & 1 hold O_inter in registers!).
        if (wk == 0u) {
            uint32_t m0 = wm * 16u;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 2u; ++ks) {
                uint32_t dk = ks * 16u;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_qk[m0 + g][dk + 2u * t]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_qk[m0 + g + 8u][dk + 2u * t]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_qk[m0 + g][dk + 8u + 2u * t]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_qk[m0 + g + 8u][dk + 8u + 2u * t]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_vnew_t[g][dk + 2u * t]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_vnew_t[g][dk + 8u + 2u * t]);
                st_mma_m16n8k16_f16(oi0, oi1, oi2, oi3, a0, a1, a2, a3, b0, b1, oi0, oi1, oi2, oi3);
            }
            uint32_t r0 = m0 + g, r1 = r0 + 8u, vc0 = 2u * t, vc1 = vc0 + 1u;
            if (r0 < clen) {
                size_t ob0 = (static_cast<size_t>(t0 + r0) * num_v_heads + hv) * 128u + v0;
                out[ob0 + vc0] = oi0; out[ob0 + vc1] = oi1;
            }
            if (r1 < clen) {
                size_t ob1 = (static_cast<size_t>(t0 + r1) * num_v_heads + hv) * 128u + v0;
                out[ob1 + vc0] = oi2; out[ob1 + vc1] = oi3;
            }
        }

        // 5. Update FP32 state: S^T[128_k, 8_v] = exp(gc_last)*S^T + K_dec^T[128_k, 32_t] * V_new[32_t, 8_v]!
        //    Scale s_buf1[tr][*] in-place by precomputed s_kdec[tr], then load K_dec^T via ldmatrix.trans!
        float s_decay = __expf(gc_last);
        for (uint32_t idx = tid; idx < 32u * 64u; idx += 128u) {
            uint32_t tr = idx >> 6, k2 = idx & 63u;
            if (tr < clen) {
                half2 sc2 = __float2half2_rn(s_kdec[tr]);
                half2* p2 = reinterpret_cast<half2*>(s_buf1[tr]) + k2;
                *p2 = __hmul2(*p2, sc2);
            }
        }
        __syncthreads();

        // 4 warps split 128 k-dims into 4 x 32 (2 M-tiles of 16 per warp x 2 K-steps = 4 MMAs/warp!).
        #pragma unroll
        for (uint32_t mt = 0u; mt < 2u; ++mt) {
            uint32_t k0 = (warp * 2u + mt) * 16u;
            uint32_t vc0 = 2u * t, vc1 = vc0 + 1u;
            float d0 = s_S[vc0][k0 + g] * s_decay;
            float d1 = s_S[vc1][k0 + g] * s_decay;
            float d2 = s_S[vc0][k0 + g + 8u] * s_decay;
            float d3 = s_S[vc1][k0 + g + 8u] * s_decay;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 2u; ++ks) {
                uint32_t dt = ks * 16u;
                uint32_t lk = dt + ((lane & 16u) >> 1) + (lane & 7u);
                uint32_t ld = k0 + (lane & 8u);
                uint32_t a0, a1, a2, a3;
                qwen4_ldmatrix_x4_trans(a0, a1, a2, a3, &s_buf1[lk][ld]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_vnew_t[g][dt + 2u * t]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_vnew_t[g][dt + 8u + 2u * t]);
                st_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
            }
            s_S[vc0][k0 + g] = d0;
            s_S[vc1][k0 + g] = d1;
            s_S[vc0][k0 + g + 8u] = d2;
            s_S[vc1][k0 + g + 8u] = d3;
        }
        __syncthreads();
    }

    // Store final FP32 S[hv, v0..v0+8, 0..128] back to state_out.
    float4* sout4 = reinterpret_cast<float4*>(state_out) + s_head_base;
    for (uint32_t idx = tid; idx < 8u * 32u; idx += 128u) {
        uint32_t vr = idx >> 5, k4 = idx & 31u;
        sout4[static_cast<size_t>(v0 + vr) * 32u + k4] = reinterpret_cast<const float4*>(s_S[vr])[k4];
    }
}

// =================================================================================================
// 10. High-Occupancy Fused `hc.down [256, 8192]` + `hc.inject [16, 8192]` FP8 (`rows <= 8`)
//     - ALL `rows = 1..8`: 272 blocks (1 row/block -> 100% of 188 SMs active, zero SM starvation!),
//       256 threads/block (512B coalesced warp loads, BOTH `uint4` loads issued upfront for K=8192!).
// =================================================================================================
template <uint32_t R>
__device__ __forceinline__ void hc_down_inj_row_block(
    float* __restrict__ y_out,
    const float* __restrict__ x,
    const uint8_t* __restrict__ wp,
    float sc,
    uint32_t row_w,
    uint32_t n_lim,
    uint32_t k_cols,
    uint32_t tid,
    uint32_t wid,
    uint32_t lane
) {
    const uint32_t k16 = k_cols >> 4;
    const uint4* wv_ptr = reinterpret_cast<const uint4*>(wp);
    float acc[R];
    #pragma unroll
    for (uint32_t r = 0u; r < R; ++r) acc[r] = 0.0f;

    auto dot_chunk = [&](uint4 wv, uint32_t idx) {
        float4 f0 = decode_fp8x4(wv.x);
        float4 f1 = decode_fp8x4(wv.y);
        float4 f2 = decode_fp8x4(wv.z);
        float4 f3 = decode_fp8x4(wv.w);
        uint32_t x4_off = idx << 2;
        #pragma unroll
        for (uint32_t r = 0u; r < R; ++r) {
            const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * k_cols) + x4_off;
            float4 x0 = __ldg(xp + 0u), x1 = __ldg(xp + 1u), x2 = __ldg(xp + 2u), x3 = __ldg(xp + 3u);
            float s = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, fmaf(f0.z, x0.z, f0.w * x0.w)));
            s = fmaf(f1.x, x1.x, fmaf(f1.y, x1.y, fmaf(f1.z, x1.z, fmaf(f1.w, x1.w, s))));
            s = fmaf(f2.x, x2.x, fmaf(f2.y, x2.y, fmaf(f2.z, x2.z, fmaf(f2.w, x2.w, s))));
            s = fmaf(f3.x, x3.x, fmaf(f3.y, x3.y, fmaf(f3.z, x3.z, fmaf(f3.w, x3.w, s))));
            acc[r] += s;
        }
    };

    if (k16 == 512u) {
        // K=8192 fast path: issue BOTH 16B loads upfront simultaneously (100% 512B warp coalesced)!
        uint4 w0 = __ldg(wv_ptr + tid);
        uint4 w1 = __ldg(wv_ptr + tid + 256u);
        dot_chunk(w0, tid);
        dot_chunk(w1, tid + 256u);
    } else {
        for (uint32_t i = tid; i < k16; i += 256u) {
            dot_chunk(__ldg(wv_ptr + i), i);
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
        float tot = s_red[tid][0] + s_red[tid][1] + s_red[tid][2] + s_red[tid][3]
                  + s_red[tid][4] + s_red[tid][5] + s_red[tid][6] + s_red[tid][7];
        y_out[static_cast<size_t>(tid) * n_lim + row_w] = tot * sc;
    }
}

// Interleave-2 HC down+inject (HIP parity; fallback path only - the WMMA
// branch above takes precedence when its launch shape is used).
__device__ __forceinline__ void hc_down_inj_pair(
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
    uint32_t row_base,
    uint32_t tid,
    uint32_t wid,
    uint32_t lane
) {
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
            wv[j] = __ldg(reinterpret_cast<const uint4*>(wmat + static_cast<size_t>(row_loc + j) * k_cols) + i);
        uint32_t x4_off = i << 2;
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            if (r < rows) {
                const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * k_cols) + x4_off;
                float4 x0 = __ldg(xp + 0u), x1 = __ldg(xp + 1u), x2 = __ldg(xp + 2u), x3 = __ldg(xp + 3u);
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
            yout[static_cast<size_t>(tid) * n_lim + row_loc + j] = tot * __ldg(scv + row_loc + j);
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
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;

    // Single-launch WMMA path for rows 4..8 (when gridDim.x == (n_down + n_inj) / 8, blockDim.x == kw * 32).
    if (rows >= 4u && rows <= 8u && gridDim.x < n_down && (k_cols & 63u) == 0u && (n_down & 7u) == 0u && (n_inj & 7u) == 0u) {
        uint32_t g = lane >> 2;
        uint32_t t = lane & 3u;
        uint32_t kw = blockDim.x >> 5;
        uint32_t n0 = blockIdx.x * 8u;
        bool is_inj = (n0 >= n_down);
        uint32_t row_base = is_inj ? (n0 - n_down) : n0;
        uint32_t n_lim = is_inj ? n_inj : n_down;
        if (row_base >= n_lim) return;
        const uint8_t* w_mat = is_inj ? w_inj : w_down;
        const float* sc_vec = is_inj ? sc_inj : sc_down;
        float* y_out = is_inj ? y_inj : y_down;

        uint32_t r_per_blk = (rows + gridDim.y - 1u) / gridDim.y;
        uint32_t r_start = blockIdx.y * r_per_blk;
        if (r_start >= rows) return;
        uint32_t r_cnt = (r_start + r_per_blk <= rows) ? r_per_blk : (rows - r_start);
        bool oka = g < r_cnt;
        const float* xr0 = x + static_cast<size_t>(oka ? (r_start + g) : 0u) * k_cols;
        uint32_t r_w = row_base + g;
        bool okw = r_w < n_lim;
        const uint8_t* w0l = w_mat + static_cast<size_t>(okw ? r_w : 0u) * k_cols;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        uint32_t k_step = kw * 64u;
        uint32_t k0 = wid * 64u;
        if (k0 < k_cols) {
            uint4 w0 = okw ? __ldg(reinterpret_cast<const uint4*>(w0l + k0 + t * 16u)) : zero4;
            uint32_t k1 = k0 + k_step;
            uint4 w1 = (okw && k1 < k_cols) ? __ldg(reinterpret_cast<const uint4*>(w0l + k1 + t * 16u)) : zero4;
            for (uint32_t k = k0; k < k_cols; k += k_step) {
                uint32_t k2 = k + 2u * k_step;
                uint4 w2 = (okw && k2 < k_cols) ? __ldg(reinterpret_cast<const uint4*>(w0l + k2 + t * 16u)) : zero4;
                const float4* xp = reinterpret_cast<const float4*>(xr0 + k + t * 16u);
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
        }
        if (kw > 1u) {
            __shared__ float2 s_red[16][32];
            if (wid > 0u) s_red[wid][lane] = make_float2(d0, d1);
            __syncthreads();
            if (wid != 0u) return;
            for (uint32_t w = 1u; w < kw; ++w) {
                float2 r = s_red[w][lane];
                d0 += r.x;
                d1 += r.y;
            }
        }
        if (oka) {
            uint32_t c0 = row_base + t * 2u;
            uint32_t c1 = c0 + 1u;
            float* yr = y_out + static_cast<size_t>(r_start + g) * n_lim;
            if (c0 < n_lim) yr[c0] = d0 * __ldg(sc_vec + c0);
            if (c1 < n_lim) yr[c1] = d1 * __ldg(sc_vec + c1);
        }
        return;
    }

    uint32_t b = blockIdx.x;
    bool is_inj = (b >= n_down);
    uint32_t row_w = is_inj ? (b - n_down) : b;
    if (is_inj && row_w >= n_inj) return;

    // Interleave-2 fallback for multi-row batches (HIP parity; the WMMA branch
    // above has precedence when its launch shape is used).
    if (rows >= 2u && (n_down & 1u) == 0u && (n_inj & 1u) == 0u && gridDim.x >= n_down && gridDim.y == 1u && blockDim.x == 256u) {
        if ((b & 1u) == 0u) {
            hc_down_inj_pair(y_down, y_inj, x, w_down, sc_down, w_inj, sc_inj, rows, n_down, n_inj, k_cols, b, tid, wid, lane);
        }
        return;
    }

    const uint8_t* wp = (is_inj ? w_inj : w_down) + static_cast<size_t>(row_w) * k_cols;
    float sc = is_inj ? __ldg(sc_inj + row_w) : __ldg(sc_down + row_w);
    float* y_out = is_inj ? y_inj : y_down;
    uint32_t n_lim = is_inj ? n_inj : n_down;

    switch (rows) {
        case 1u: hc_down_inj_row_block<1u>(y_out, x, wp, sc, row_w, n_lim, k_cols, tid, wid, lane); return;
        case 2u: hc_down_inj_row_block<2u>(y_out, x, wp, sc, row_w, n_lim, k_cols, tid, wid, lane); return;
        case 3u: hc_down_inj_row_block<3u>(y_out, x, wp, sc, row_w, n_lim, k_cols, tid, wid, lane); return;
        case 4u: hc_down_inj_row_block<4u>(y_out, x, wp, sc, row_w, n_lim, k_cols, tid, wid, lane); return;
        case 5u: hc_down_inj_row_block<5u>(y_out, x, wp, sc, row_w, n_lim, k_cols, tid, wid, lane); return;
        case 6u: hc_down_inj_row_block<6u>(y_out, x, wp, sc, row_w, n_lim, k_cols, tid, wid, lane); return;
        case 7u: hc_down_inj_row_block<7u>(y_out, x, wp, sc, row_w, n_lim, k_cols, tid, wid, lane); return;
        default: hc_down_inj_row_block<8u>(y_out, x, wp, sc, row_w, n_lim, k_cols, tid, wid, lane); return;
    }
}

// =================================================================================================
// 11. Pass-1 High-Impact Launch Fusions:
//     (a) `smalltide_qwen4_hc_inject_moe_f32`: fuses `moe_post_rows` + `shared_gate_add` + `hc_inject` + `next_norm`
//     (b) `smalltide_qwen4_router_topk8_group_256`: fuses `router_softmax_topk8` + `x->x16` + 256-expert grouper
//     (c) `smalltide_vec_copy_batch_f32`: up to 48 float buffer copies in 1 launch
//     (d) `smalltide_qwen4_gdn_recurrent_rollback_batch_f32`: all 30 GDN rollback replays in 1 launch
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
                float4 v = __ldg(mp + static_cast<size_t>(k) * h4 + i);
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
                float4 sv = __ldg(sp + i);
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
            float4 s0 = __ldg(sp + tid), s1 = __ldg(sp + tid + 256u);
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
                float4 sv = __ldg(sp + i);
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
        float4 w0 = __ldg(wp + tid);
        op[tid] = make_float4(r0.x * inv * (1.0f + w0.x), r0.y * inv * (1.0f + w0.y), r0.z * inv * (1.0f + w0.z), r0.w * inv * (1.0f + w0.w));
        float4 w1 = __ldg(wp + tid + 256u);
        op[tid + 256u] = make_float4(r1.x * inv * (1.0f + w1.x), r1.y * inv * (1.0f + w1.y), r1.z * inv * (1.0f + w1.z), r1.w * inv * (1.0f + w1.w));
    } else {
        for (uint32_t i = tid; i < h4; i += 256u) {
            float4 hv = hp[i], wv = __ldg(wp + i);
            op[i] = make_float4(hv.x * inv * (1.0f + wv.x), hv.y * inv * (1.0f + wv.y), hv.z * inv * (1.0f + wv.z), hv.w * inv * (1.0f + wv.w));
        }
    }
}

// Fused 256-expert softmax+top8 router + `x -> x16` + grouped MoE work/pairs builder (`rows <= 16`).
// Each warp handles one row's 256-expert softmax+top8 purely in registers (8 elems/lane, 0 __syncthreads!),
// then all 256 threads cooperatively group the 256 experts in 1 single kernel launch!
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
    __half* __restrict__ x16,
    const float* __restrict__ x,
    uint32_t n_x
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wid = tid >> 5;

    // 1. Convert `x` [rows * hidden] f32 -> `x16` f16 (skipped when n_x == 0, i.e. pre-converted in hc_up!)
    if (n_x > 0u) {
        const uint32_t n4 = n_x >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        uint2* x16_2 = reinterpret_cast<uint2*>(x16);
        for (uint32_t i = tid; i < n4; i += 256u) {
            float4 fv = __ldg(x4 + i);
            __half2 h0 = __float22half2_rn(make_float2(fv.x, fv.y));
            __half2 h1 = __float22half2_rn(make_float2(fv.z, fv.w));
            x16_2[i] = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
        }
    }

    // 2. Warp-per-row softmax + top-8 over 256 experts + O(1) shared atomicOr bitmask (ZERO extra syncs!)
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
            float v = (e < num_experts) ? __ldg(rl + e) : -1e30f;
            vals[j] = v;
            rmax = fmaxf(rmax, v);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, off));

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
            // NaN-safe (#18): a NaN row would leave `bi = 0xFFFFFFFF`, an out-of-bounds expert id.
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
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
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

    // 3. Group all 256 experts into `(work, pairs)` in O(1) per thread!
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
        uint32_t w_up = __shfl_up_sync(0xFFFFFFFFu, w_inc, d);
        uint32_t o_up = __shfl_up_sync(0xFFFFFFFFu, o_inc, d);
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
// Updates `ssm[li]` in-place for `rows` tokens, skipping `q` norm + `out` dot/store (~40% less work + 29 fewer barriers!).
// Grid: (num_v_heads=32, 8, n_layers=30), Block: 128.
extern "C" __global__ __launch_bounds__(128, 4) void smalltide_qwen4_gdn_recurrent_rollback_batch_f32(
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
        const float4* k4p = reinterpret_cast<const float4*>(row_ptr + key_dim + static_cast<size_t>(hk) * 128u);
        float4 kv = __ldg(k4p + lane);
        float ksq = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w)));
        float k_inv = rsqrtf(wave32_sum(ksq) + 1e-6f);
        kv.x *= k_inv; kv.y *= k_inv; kv.z *= k_inv; kv.w *= k_inv;

        float decay = expf(__ldg(g + static_cast<size_t>(t) * num_v_heads + hv));
        float bt = __ldg(beta + static_cast<size_t>(t) * num_v_heads + hv);
        float4 vv = __ldg(reinterpret_cast<const float4*>(row_ptr + 2u * key_dim + static_cast<size_t>(hv) * 128u + v0));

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
// Fused FP8 LM-head chunked greedy argmax + mapped coherent ring publish kernels (1:1 with HIP)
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
    uint32_t warp,
    float s_val[8][4],
    uint32_t s_idx[8][4]
) {
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const bool use_256 = ((k_cols & 31u) == 0u) && ((reinterpret_cast<uintptr_t>(w_fp8) & 31u) == 0u);
    const uint32_t k16 = k_cols >> 4;
    const uint32_t k32 = k_cols >> 5;
    uint32_t v = v_base;

    auto dot_u32_f4 = [](uint32_t ww, const float4& xv) -> float {
        float4 f = decode_fp8x4(ww);
        return fmaf(f.x, xv.x, fmaf(f.y, xv.y, fmaf(f.z, xv.z, f.w * xv.w)));
    };

    for (; v + V <= v_end; v += V) {
        if (use_256) {
            for (uint32_t r = 0u; r < rows; ++r) {
                const float4* xr = x4 + static_cast<size_t>(r) * (k_cols >> 2);
                float acc[V];
                #pragma unroll
                for (uint32_t s = 0u; s < V; ++s) acc[s] = 0.0f;
                #pragma unroll 1
                for (uint32_t c = lane; c < k32; c += 32u) {
                    const uint32_t base4 = c << 3;
                    uint4 wl[V], wh[V];
                    #pragma unroll
                    for (uint32_t s = 0u; s < V; ++s) {
                        const uint8_t* wp = w_fp8 + static_cast<size_t>(v + s) * k_cols + (c << 5);
                        st_ld_efl2_256(wp, wl[s], wh[s]);
                    }
                    float4 xv = __ldg(xr + base4 + 0u);
                    #pragma unroll
                    for (uint32_t s = 0u; s < V; ++s) acc[s] += dot_u32_f4(wl[s].x, xv);
                    xv = __ldg(xr + base4 + 1u);
                    #pragma unroll
                    for (uint32_t s = 0u; s < V; ++s) acc[s] += dot_u32_f4(wl[s].y, xv);
                    xv = __ldg(xr + base4 + 2u);
                    #pragma unroll
                    for (uint32_t s = 0u; s < V; ++s) acc[s] += dot_u32_f4(wl[s].z, xv);
                    xv = __ldg(xr + base4 + 3u);
                    #pragma unroll
                    for (uint32_t s = 0u; s < V; ++s) acc[s] += dot_u32_f4(wl[s].w, xv);
                    xv = __ldg(xr + base4 + 4u);
                    #pragma unroll
                    for (uint32_t s = 0u; s < V; ++s) acc[s] += dot_u32_f4(wh[s].x, xv);
                    xv = __ldg(xr + base4 + 5u);
                    #pragma unroll
                    for (uint32_t s = 0u; s < V; ++s) acc[s] += dot_u32_f4(wh[s].y, xv);
                    xv = __ldg(xr + base4 + 6u);
                    #pragma unroll
                    for (uint32_t s = 0u; s < V; ++s) acc[s] += dot_u32_f4(wh[s].z, xv);
                    xv = __ldg(xr + base4 + 7u);
                    #pragma unroll
                    for (uint32_t s = 0u; s < V; ++s) acc[s] += dot_u32_f4(wh[s].w, xv);
                }
                #pragma unroll
                for (uint32_t s = 0u; s < V; ++s) {
                    float logit = wave32_sum(acc[s]) * __ldg(row_scales + v + s);
                    if (lane == 0u && logit > s_val[r][warp]) { s_val[r][warp] = logit; s_idx[r][warp] = v + s; }
                }
            }
        } else {
            for (uint32_t r = 0u; r < rows; ++r) {
                const float4* xr = x4 + static_cast<size_t>(r) * (k_cols >> 2);
                float acc[V];
                #pragma unroll
                for (uint32_t s = 0u; s < V; ++s) acc[s] = 0.0f;
                #pragma unroll 1
                for (uint32_t c = lane; c < k16; c += 32u) {
                    const uint32_t base4 = c << 2;
                    uint4 w[V];
                    #pragma unroll
                    for (uint32_t s = 0u; s < V; ++s) {
                        w[s] = __ldg(reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(v + s) * k_cols) + c);
                    }
                    float4 xv = __ldg(xr + base4 + 0u);
                    #pragma unroll
                    for (uint32_t s = 0u; s < V; ++s) acc[s] += dot_u32_f4(w[s].x, xv);
                    xv = __ldg(xr + base4 + 1u);
                    #pragma unroll
                    for (uint32_t s = 0u; s < V; ++s) acc[s] += dot_u32_f4(w[s].y, xv);
                    xv = __ldg(xr + base4 + 2u);
                    #pragma unroll
                    for (uint32_t s = 0u; s < V; ++s) acc[s] += dot_u32_f4(w[s].z, xv);
                    xv = __ldg(xr + base4 + 3u);
                    #pragma unroll
                    for (uint32_t s = 0u; s < V; ++s) acc[s] += dot_u32_f4(w[s].w, xv);
                }
                #pragma unroll
                for (uint32_t s = 0u; s < V; ++s) {
                    float logit = wave32_sum(acc[s]) * __ldg(row_scales + v + s);
                    if (lane == 0u && logit > s_val[r][warp]) { s_val[r][warp] = logit; s_idx[r][warp] = v + s; }
                }
            }
        }
    }
    for (; v < v_end; ++v) {
        const uint8_t* wr = w_fp8 + static_cast<size_t>(v) * k_cols;
        float sc_w = __ldg(row_scales + v);
        for (uint32_t r = 0u; r < rows; ++r) {
            const float4* xr = x4 + static_cast<size_t>(r) * (k_cols >> 2);
            float acc = 0.0f;
            if (use_256) {
                #pragma unroll 1
                for (uint32_t c = lane; c < k32; c += 32u) {
                    const uint32_t base4 = c << 3;
                    uint4 wl, wh;
                    st_ld_efl2_256(wr + (c << 5), wl, wh);
                    acc += dot_u32_f4(wl.x, __ldg(xr + base4 + 0u));
                    acc += dot_u32_f4(wl.y, __ldg(xr + base4 + 1u));
                    acc += dot_u32_f4(wl.z, __ldg(xr + base4 + 2u));
                    acc += dot_u32_f4(wl.w, __ldg(xr + base4 + 3u));
                    acc += dot_u32_f4(wh.x, __ldg(xr + base4 + 4u));
                    acc += dot_u32_f4(wh.y, __ldg(xr + base4 + 5u));
                    acc += dot_u32_f4(wh.z, __ldg(xr + base4 + 6u));
                    acc += dot_u32_f4(wh.w, __ldg(xr + base4 + 7u));
                }
            } else {
                const uint4* w4 = reinterpret_cast<const uint4*>(wr);
                #pragma unroll 1
                for (uint32_t c = lane; c < k16; c += 32u) {
                    const uint32_t base4 = c << 2;
                    uint4 w = __ldg(w4 + c);
                    acc += dot_u32_f4(w.x, __ldg(xr + base4 + 0u));
                    acc += dot_u32_f4(w.y, __ldg(xr + base4 + 1u));
                    acc += dot_u32_f4(w.z, __ldg(xr + base4 + 2u));
                    acc += dot_u32_f4(w.w, __ldg(xr + base4 + 3u));
                }
            }
            float logit = wave32_sum(acc) * sc_w;
            if (lane == 0u && logit > s_val[r][warp]) { s_val[r][warp] = logit; s_idx[r][warp] = v; }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void smalltide_qwen4_lmhead_argmax_f32(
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

    __shared__ float s_val[8][4];
    __shared__ uint32_t s_idx[8][4];
    if (lane == 0u) {
        for (uint32_t r = 0u; r < rows; ++r) {
            s_val[r][warp] = -3.4028235e38f;
            s_idx[r][warp] = 0u;
        }
    }
    __syncwarp(0xFFFFFFFFu);
    st_pdl_wait();
    lmhead_argmax_rows_impl<2u>(x, w_fp8, row_scales, rows, k_cols, v_base, v_end, lane, warp, s_val, s_idx);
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
    st_pdl_wait();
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
        float ov = __shfl_down_sync(0xFFFFFFFFu, best, off);
        uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_idx, off);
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
// Device-side Mapped Doorbell Ring for Graph-Captured CPU-Overlapped MoE Misses
// (adapted from Basalt's mapped doorbell pattern, MIT).
//
// Global header (64 B at offset 0 of `mapped_ring`):
//   @0:     active_step_seq (u64)  host release-writes before launching AutoGraph
//   @8:     active_rows     (u32)  1..=8
// Layer slot `l` starts at `64 + l * 545344` (545,344 B = 532.56 KiB per layer, 64 B aligned):
//   @0:     req_seq    (u64)  GPU release-writes `step_seq` once payload ready
//   @8:     done_seq   (u64)  CPU release-writes `step_seq` (or GPU directly if miss_count==0)
//   @16:    miss_count (u32)  0..=64 missed (row, k) pairs
//   @20:    rows       (u32)  1..=8 active rows
//   @24:    abort      (u32)  host sets 1 on shutdown/error so GPU spin exits cleanly
//   @64:    route_ids  (u16[64])
//   @192:   route_wts  (f32[64])
//   @448:   miss_pairs (u16[64]) packed (r * 8 + k)
//   @576:   x_q8       (i8[8 * 2048])  Q8Row16 quantized activations (16,384 B)
//   @16960: x_scales   (f32[8 * 128])  0.5 * (amax / 127.0) per 16-elem block (4,096 B)
//   @21056: out_f32    (f32[64 * 2048]) CPU-computed missed (r, k) outputs (524,288 B)
// =================================================================================================

__device__ __forceinline__ void st_release_sys_u64(uint64_t* ptr, uint64_t val) {
#if __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory");
#else
    __threadfence_system();
    *reinterpret_cast<volatile uint64_t*>(ptr) = val;
    __threadfence_system();
#endif
}

__device__ __forceinline__ uint64_t ld_acquire_sys_u64(const uint64_t* ptr) {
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

// Grid: (1, 1, 1), Block: 256.
// When `step_seq == 0`, reads `step_seq` coherently from `mapped_ring[0..8]` so CUDA Graphs
// need ZERO `cuGraphExecKernelNodeSetParams` updates across steps!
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

    // Parallel coalesced route publish + VRAM hit check across `tid < np` (<= 64 threads),
    // overlapped with `tid == 64` reading `step_seq` from the 64 B mapped ring header!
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
            : ld_acquire_sys_u64(reinterpret_cast<const uint64_t*>(mapped_ring));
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
        *reinterpret_cast<uint32_t*>(slot + 16u) = mc;
        *reinterpret_cast<uint32_t*>(slot + 20u) = rows;
        // Mirror miss_count into VRAM so `doorbell_wait_scatter` exits on zero-miss
        // layers with ZERO PCIe reads, also on the unfused/single-row path (HIP parity).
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
        // Quantize ONLY rows that actually missed across all 256 threads with 16 B uint4 PCIe stores!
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
        __syncthreads();
    }

    if (tid == 0u) {
        st_release_sys_u64(reinterpret_cast<uint64_t*>(slot + 0u), s_seq);
    }
}

// Grid: (1, 1, 1), Block: 256.
// Fuses 256-expert `router_softmax_topk8` + `doorbell_publish` + `moe_group_rows_256` + `x->x16`
// into ONE launch for `rows <= 8`. Rings the mapped CPU doorbell BEFORE `work`/`pairs` and `x->x16`
// writes (waking the CPU worker ~25 us earlier) and mirrors `mc` to VRAM `work[1023]` (`desc+4092`)
// so `wait_scatter` skips zero-miss layers with ZERO PCIe reads!
extern "C" __global__ void smalltide_qwen4_router_doorbell_group_256(
    uint32_t* __restrict__ work,
    uint32_t* __restrict__ pairs,
    uint32_t* __restrict__ route,
    const float* __restrict__ router_logits,
    const uint32_t* __restrict__ slot_table,
    __half* __restrict__ x16,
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

    // Preload resident slot for expert `tid` while warps run softmax+top8.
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

    // 1. Warp-per-row softmax + top-8 over <=256 experts (zero __syncthreads inside!)
    if (wid < rows) {
        const uint32_t r = wid;
        const float* rl = router_logits + static_cast<size_t>(r) * num_experts;
        float vals[8];
        float rmax = -1e30f;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            uint32_t e = j * 32u + lane;
            float v = (e < num_experts) ? __ldg(rl + e) : -1e30f;
            vals[j] = v;
            rmax = fmaxf(rmax, v);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, off));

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
            // NaN-safe (#18): a NaN row would leave `bi = 0xFFFFFFFF`, an out-of-bounds expert id.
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
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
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

    // 2. Coalesced PCIe route publish + miss mask (`tid < np_total`) AND O(1) 256-expert resident grouping.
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
        uint32_t w_up = __shfl_up_sync(0xFFFFFFFFu, w_inc, d);
        uint32_t o_up = __shfl_up_sync(0xFFFFFFFFu, o_inc, d);
        if (lane >= d) { w_inc += w_up; o_inc += o_up; }
    }
    if (lane == 31u) { s_wsum[wid] = w_inc; s_osum[wid] = o_inc; }
    uint32_t wi0 = w_inc - nw;
    uint32_t off = o_inc - cnt;
    __syncthreads();

    // 3. Warp 0 compacts misses + prefix sums + writes VRAM `work[1023] = mc`;
    //    concurrently Warp 1 (`tid == 32`) loads `step_seq` from mapped ring header!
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
        *reinterpret_cast<uint32_t*>(slot_ring + 16u) = mc;
        *reinterpret_cast<uint32_t*>(slot_ring + 20u) = rows;
        work[1023u] = mc;
        s_miss_cnt = mc;
        s_n_act = n_act;
    } else if (tid == 32u) {
        s_seq = (step_seq != 0ull)
            ? step_seq
            : ld_acquire_sys_u64(reinterpret_cast<const uint64_t*>(mapped_ring));
    }
    __syncthreads();

    // 4. Quantize ONLY missed rows (`uint4` PCIe stores) and ring doorbell IMMEDIATELY before Step 5!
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
        __syncthreads();
    }
    if (tid == 0u) {
        st_release_sys_u64(reinterpret_cast<uint64_t*>(slot_ring + 0u), s_seq);
    }

    // 5. Emit resident `pairs`/`work` and convert `x -> x16` (overlaps with CPU wakeup over PCIe!).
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
        const uint32_t n4 = (rows * hidden) >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        uint2* x16_2 = reinterpret_cast<uint2*>(x16);
        for (uint32_t i = tid; i < n4; i += 256u) {
            float4 fv = __ldg(x4 + i);
            __half2 h0 = __float22half2_rn(make_float2(fv.x, fv.y));
            __half2 h1 = __float22half2_rn(make_float2(fv.z, fv.w));
            x16_2[i] = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
        }
    }
}

// Grid: (1, 1, 1), Block: 256.
// When `d_mc_vram != nullptr` (mirrored from `router_doorbell_group_256` at `desc+4092`), zero-miss
// layers return immediately from L2/VRAM with ZERO PCIe reads and ZERO `__syncthreads()`!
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
            : *reinterpret_cast<const volatile uint32_t*>(slot + 16u);
        s_mc = mc;
        if (mc > 0u) {
            uint64_t seq = (step_seq != 0ull)
                ? step_seq
                : ld_acquire_sys_u64(reinterpret_cast<const uint64_t*>(mapped_ring));
            const uint64_t* done_ptr = reinterpret_cast<const uint64_t*>(slot + 8u);
            const uint32_t* abort_ptr = reinterpret_cast<const uint32_t*>(slot + 24u);
            uint32_t spins = 0u;
            while (ld_acquire_sys_u64(done_ptr) < seq) {
                st_spin_sleep();
                if ((++spins & 255u) == 0u) {
                    if (*reinterpret_cast<const volatile uint32_t*>(abort_ptr) != 0u) {
                        s_mc = 0u;
                        break;
                    }
                    if (spins > 20000000u) {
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
        s_pairs[tid] = *reinterpret_cast<const volatile uint16_t*>(slot + 448u + tid * 2u);
    }
    __syncthreads();

    uint32_t h4 = hidden >> 2;
    const float4* src_base = reinterpret_cast<const float4*>(slot + 21056u);
    float4* dst_base = reinterpret_cast<float4*>(moe_tmp);
    for (uint32_t m = 0u; m < mc; ++m) {
        uint32_t dst_slot = static_cast<uint32_t>(s_pairs[m]);
        const float4* src = src_base + static_cast<size_t>(m) * h4;
        float4* dst = dst_base + static_cast<size_t>(dst_slot) * h4;
        for (uint32_t i = tid; i < h4; i += blockDim.x) {
            // `__ldcv` bypasses L1 cache so host CPU PCIe writes are always read coherently!
            dst[i] = __ldcv(src + i);
        }
    }
}
