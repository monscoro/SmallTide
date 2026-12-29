// SmallTide CUDA (sm_120) Inkling-2-Mini Specialized Layer & Coherent Rescue Kernels.

#pragma once

extern "C" __global__ void smalltide_head_l2_clip_f32(
    float* __restrict__ x,
    const float* __restrict__ scale,
    uint32_t n_heads,
    uint32_t head_dim,
    float threshold
) {
    uint32_t h = blockIdx.x;
    if (h >= n_heads) return;
    float* row = x + static_cast<size_t>(h) * head_dim;
    const float* srow = (scale != nullptr) ? (scale + static_cast<size_t>(h) * head_dim) : nullptr;

    float local_sq = 0.0f;
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float v = row[d];
        if (srow != nullptr) {
            v *= srow[d];
            row[d] = v;
        }
        local_sq = fmaf(v, v, local_sq);
    }

    __shared__ float wsum[4];
    float s = wave32_sum(local_sq);
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    if (lane == 0u) wsum[wid] = s;
    __syncthreads();

    __shared__ float factor;
    if (threadIdx.x == 0u) {
        float total = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        float norm = sqrtf(total) + 1e-6f;
        float clip = threshold / norm;
        factor = (clip < 1.0f) ? clip : 1.0f;
    }
    __syncthreads();

    float f = factor;
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) row[d] *= f;
}

extern "C" __global__ void smalltide_value_norm_no_gamma_f32(
    float* __restrict__ v,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    float eps
) {
    uint32_t h = blockIdx.x;
    if (h >= n_kv_heads) return;
    float* row = v + static_cast<size_t>(h) * head_dim;

    float local_sq = 0.0f;
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float val = row[d];
        local_sq = fmaf(val, val, local_sq);
    }

    __shared__ float wsum[4];
    float s = wave32_sum(local_sq);
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    if (lane == 0u) wsum[wid] = s;
    __syncthreads();

    __shared__ float inv_rms;
    if (threadIdx.x == 0u) {
        float total = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        inv_rms = rsqrtf(total / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    float ir = inv_rms;
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) row[d] *= ir;
}

extern "C" __global__ void smalltide_gate_attn_sigmoid_mul_f32(
    float* __restrict__ out,
    const float* __restrict__ attn,
    const float* __restrict__ gate,
    uint32_t n
) {
    if ((n & 3u) == 0u) {
        uint32_t i4 = blockIdx.x * blockDim.x + threadIdx.x;
        if (i4 >= (n >> 2)) return;
        float4 a = reinterpret_cast<const float4*>(attn)[i4];
        float4 g = reinterpret_cast<const float4*>(gate)[i4];
        reinterpret_cast<float4*>(out)[i4] = make_float4(
            a.x / (1.0f + expf(-g.x)),
            a.y / (1.0f + expf(-g.y)),
            a.z / (1.0f + expf(-g.z)),
            a.w / (1.0f + expf(-g.w))
        );
        return;
    }
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = 1.0f / (1.0f + expf(-gate[i]));
    out[i] = attn[i] * g;
}

extern "C" __global__ void smalltide_attn_res_mix_f32(
    float* __restrict__ out,
    const float* __restrict__ blocks,
    const float* __restrict__ cur,
    const float* __restrict__ queries,
    uint32_t num_blocks,
    uint32_t num_queries,
    uint32_t hidden,
    float eps,
    uint32_t normalize_values
) {
    uint32_t q_idx = blockIdx.x;
    if (q_idx >= num_queries) return;

    const float* query = queries + static_cast<size_t>(q_idx) * hidden;
    float* out_row = out + static_cast<size_t>(q_idx) * hidden;

    uint32_t total_states = num_blocks + 1u;
    __shared__ float s_scores[16];
    __shared__ float s_inv_rms[16];
    __shared__ float s_warp[8];

    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    float inv_sqrt_h = rsqrtf(static_cast<float>(hidden));

    for (uint32_t s = 0u; s < total_states; ++s) {
        const float* st = (s < num_blocks) ? (blocks + static_cast<size_t>(s) * hidden) : cur;
        float sq = 0.0f;
        for (uint32_t d = threadIdx.x; d < hidden; d += blockDim.x) {
            float v = st[d];
            sq = fmaf(v, v, sq);
        }
        float ws = wave32_sum(sq);
        if (lane == 0u) s_warp[wid] = ws;
        __syncthreads();
        if (threadIdx.x == 0u) {
            float tot = 0.0f;
            for (uint32_t w = 0u; w < 8u; ++w) tot += s_warp[w];
            s_inv_rms[s] = rsqrtf(tot / static_cast<float>(hidden) + eps);
        }
        __syncthreads();

        float ir = s_inv_rms[s];
        float dot = 0.0f;
        for (uint32_t d = threadIdx.x; d < hidden; d += blockDim.x) {
            dot = fmaf(st[d] * ir, query[d], dot);
        }
        float wd = wave32_sum(dot);
        if (lane == 0u) s_warp[wid] = wd;
        __syncthreads();
        if (threadIdx.x == 0u) {
            float tot = 0.0f;
            for (uint32_t w = 0u; w < 8u; ++w) tot += s_warp[w];
            s_scores[s] = tot * inv_sqrt_h;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0u) {
        float m = s_scores[0];
        for (uint32_t s = 1u; s < total_states; ++s) m = fmaxf(m, s_scores[s]);
        float sum = 0.0f;
        for (uint32_t s = 0u; s < total_states; ++s) {
            s_scores[s] = expf(s_scores[s] - m);
            sum += s_scores[s];
        }
        float inv = 1.0f / fmaxf(sum, 1e-12f);
        for (uint32_t s = 0u; s < total_states; ++s) s_scores[s] *= inv;
    }
    __syncthreads();

    for (uint32_t d = threadIdx.x; d < hidden; d += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t s = 0u; s < total_states; ++s) {
            const float* st = (s < num_blocks) ? (blocks + static_cast<size_t>(s) * hidden) : cur;
            float v = st[d];
            if (normalize_values != 0u) v *= s_inv_rms[s];
            acc = fmaf(s_scores[s], v, acc);
        }
        out_row[d] = acc;
    }
}

extern "C" __global__ void smalltide_gemv_f32(
    float* __restrict__ y,
    const float* __restrict__ x,
    const float* __restrict__ w,
    uint32_t n_rows,
    uint32_t k_cols
) {
    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + wid;
    if (row >= n_rows) return;

    const float4* w_vec = reinterpret_cast<const float4*>(w + static_cast<size_t>(row) * k_cols);
    const float4* x_vec = reinterpret_cast<const float4*>(x);
    uint32_t k4 = k_cols >> 2;
    float acc = 0.0f;
    for (uint32_t i = lane; i < k4; i += 32u) {
        float4 wv = w_vec[i];
        float4 xv = x_vec[i];
        acc = fmaf(wv.x, xv.x, acc);
        acc = fmaf(wv.y, xv.y, acc);
        acc = fmaf(wv.z, xv.z, acc);
        acc = fmaf(wv.w, xv.w, acc);
    }
    float sum = wave32_sum(acc);
    if (lane == 0u) y[row] = sum;
}

// Relative-position logits table[row-head][dist] = r[row-head] . rel_proj[dist] (16 coefficients).
// A thread keeps one distance's 16 projection values in registers and walks REL_ROWS row-heads
// (their 16 r values are a broadcast load), so the projection table is read once per block
// instead of once per row-head, and a warp writes 128 contiguous bytes of a table row.
// Grid (ceil(rel_extent / 128), ceil(n_heads / REL_ROWS)), block 128.
#define REL_ROWS 256u
extern "C" __global__ void smalltide_rel_table_f32(
    float* __restrict__ table,
    const float* __restrict__ r,
    const float* __restrict__ rel_proj,
    uint32_t n_heads,
    uint32_t rel_extent
) {
    uint32_t dist = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t qh0 = blockIdx.y * REL_ROWS;
    if (dist >= rel_extent) return;
    const float4* p = reinterpret_cast<const float4*>(rel_proj + static_cast<size_t>(dist) * 16u);
    float4 p0 = p[0], p1 = p[1], p2 = p[2], p3 = p[3];
    uint32_t qh1 = min(qh0 + REL_ROWS, n_heads);
    for (uint32_t qh = qh0; qh < qh1; ++qh) {
        const float4* rp = reinterpret_cast<const float4*>(r + static_cast<size_t>(qh) * 16u);
        float4 r0 = rp[0], r1 = rp[1], r2 = rp[2], r3 = rp[3];
        float acc = 0.0f;
        acc = fmaf(p0.x, r0.x, acc); acc = fmaf(p0.y, r0.y, acc); acc = fmaf(p0.z, r0.z, acc); acc = fmaf(p0.w, r0.w, acc);
        acc = fmaf(p1.x, r1.x, acc); acc = fmaf(p1.y, r1.y, acc); acc = fmaf(p1.z, r1.z, acc); acc = fmaf(p1.w, r1.w, acc);
        acc = fmaf(p2.x, r2.x, acc); acc = fmaf(p2.y, r2.y, acc); acc = fmaf(p2.z, r2.z, acc); acc = fmaf(p2.w, r2.w, acc);
        acc = fmaf(p3.x, r3.x, acc); acc = fmaf(p3.y, r3.y, acc); acc = fmaf(p3.z, r3.z, acc); acc = fmaf(p3.w, r3.w, acc);
        table[static_cast<size_t>(qh) * rel_extent + dist] = acc;
    }
}


extern "C" __global__ void smalltide_loop_control_prep_f32(
    float* __restrict__ out,
    const float* __restrict__ cur,
    const float* __restrict__ msg,
    uint32_t hidden,
    float eps
) {
    const float* src = (blockIdx.x == 0u) ? cur : msg;
    float* dst = out + static_cast<size_t>(blockIdx.x) * hidden;

    float sq = 0.0f;
    for (uint32_t d = threadIdx.x; d < hidden; d += blockDim.x) {
        float v = src[d];
        sq = fmaf(v, v, sq);
    }
    __shared__ float s_warp[8];
    float ws = wave32_sum(sq);
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    if (lane == 0u) s_warp[wid] = ws;
    __syncthreads();

    __shared__ float inv_rms;
    if (threadIdx.x == 0u) {
        float tot = 0.0f;
        for (uint32_t w = 0u; w < 8u; ++w) tot += s_warp[w];
        inv_rms = rsqrtf(tot / static_cast<float>(hidden) + eps);
    }
    __syncthreads();

    float ir = inv_rms;
    for (uint32_t d = threadIdx.x; d < hidden; d += blockDim.x) dst[d] = src[d] * ir;
}

extern "C" __global__ void smalltide_loop_control_apply_f32(
    float* __restrict__ out,
    const float* __restrict__ cur,
    const float* __restrict__ msg,
    const float* __restrict__ gain_raw,
    const float* __restrict__ forget_raw,
    uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = tanhf(gain_raw[i]);
    float f = tanhf(forget_raw[i]);
    out[i] = (1.0f - f) * cur[i] + g * msg[i];
}

extern "C" __global__ void smalltide_vec_add_f32(
    float* __restrict__ out,
    const float* __restrict__ a,
    const float* __restrict__ b,
    uint32_t n
) {
    st_pdl_wait();
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if ((n & 3u) == 0u && (((uintptr_t)out | (uintptr_t)a | (uintptr_t)b) & 15u) == 0u) {
        uint32_t n4 = n >> 2;
        if (i < n4) {
            float4 va = reinterpret_cast<const float4*>(a)[i];
            float4 vb = reinterpret_cast<const float4*>(b)[i];
            reinterpret_cast<float4*>(out)[i] = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
        }
        return;
    }
    if (i < n) out[i] = a[i] + b[i];
}

extern "C" __global__ void smalltide_vec_scale_f32(
    float* __restrict__ x,
    float alpha,
    uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= alpha;
}

extern "C" __global__ void smalltide_vec_copy_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    uint32_t n
) {
    st_pdl_wait();
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if ((n & 3u) == 0u && (((uintptr_t)dst | (uintptr_t)src) & 15u) == 0u) {
        const uint32_t n4 = n >> 2;
        if (i < n4) {
            reinterpret_cast<float4*>(dst)[i] = reinterpret_cast<const float4*>(src)[i];
        }
        return;
    }
    if (i < n) dst[i] = src[i];
}

extern "C" __global__ void smalltide_zero_f32(
    float* __restrict__ dst,
    uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = 0.0f;
}

extern "C" __global__ void smalltide_final_logit_softcap_f32(
    float* __restrict__ logits,
    uint32_t vocab_size,
    float cap
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= vocab_size) return;
    logits[i] = cap * tanhf(logits[i] / cap);
}

extern "C" __global__ void smalltide_argmax_partial_f32(
    float* __restrict__ out_vals,
    uint32_t* __restrict__ out_idx,
    const float* __restrict__ x,
    uint32_t n
) {
    uint32_t stride = gridDim.x * blockDim.x;
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    float best_v = -1e38f;
    uint32_t best_i = 0u;
    for (uint32_t i = tid; i < n; i += stride) {
        float v = x[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    __shared__ float s_val[256];
    __shared__ uint32_t s_idx[256];
    s_val[threadIdx.x] = best_v;
    s_idx[threadIdx.x] = best_i;
    __syncthreads();
    for (uint32_t off = 128u; off > 0u; off >>= 1) {
        if (threadIdx.x < off) {
            if (s_val[threadIdx.x + off] > s_val[threadIdx.x]) {
                s_val[threadIdx.x] = s_val[threadIdx.x + off];
                s_idx[threadIdx.x] = s_idx[threadIdx.x + off];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) {
        out_vals[blockIdx.x] = s_val[0];
        out_idx[blockIdx.x] = s_idx[0];
    }
}

// Coherent system-scope route-write + ticket publish for inline rescue handoff.
extern "C" __global__ void smalltide_rescue_write_route(
    uint32_t* __restrict__ dst,
    const uint32_t* __restrict__ src,
    uint32_t n,
    uint32_t sentinel_idx,
    uint32_t ticket
) {
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        st_sys_store_relaxed(dst + i, src[i]);
    }
    st_wave_barrier();
    st_sys_fence_acq_rel();
    if (threadIdx.x == 0u) {
        st_sys_store_release(dst + sentinel_idx, ticket);
    }
}

extern "C" __global__ void smalltide_rescue_apply_patch(
    uint32_t* __restrict__ slot_table,
    const uint32_t* __restrict__ patch_hdr,
    const uint32_t* __restrict__ full_table,
    uint32_t total_entries,
    uint32_t* __restrict__ probe,
    uint32_t layer_id,
    uint32_t ticket
) {
    if (threadIdx.x == 0u && probe != nullptr) {
        st_sys_store_release(probe + 0, (ticket << 12) | ((layer_id & 0xFFu) << 4) | 3u);
    }
    uint32_t n = st_sys_load_relaxed(patch_hdr);
    if (n == 0u) {
        if (threadIdx.x == 0u && probe != nullptr) {
            st_sys_store_release(probe + 0, (ticket << 12) | ((layer_id & 0xFFu) << 4) | 4u);
        }
        return;
    }
    st_sys_fence_acq_rel();
    if (n != 0xFFFFFFFEu) {
        if (n == 0xFFFFFFFFu) {
            for (uint32_t i = threadIdx.x; i < total_entries; i += blockDim.x) {
                slot_table[i] = st_sys_load_relaxed(full_table + i);
            }
        } else {
            for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
                uint32_t idx = st_sys_load_relaxed(patch_hdr + 1u + 2u * i);
                uint32_t val = st_sys_load_relaxed(patch_hdr + 2u + 2u * i);
                if (idx < total_entries) slot_table[idx] = val;
            }
        }
    }
    if (threadIdx.x == 0u && probe != nullptr) {
        st_sys_store_relaxed(probe + 1, n);
        st_sys_store_release(probe + 0, (ticket << 12) | ((layer_id & 0xFFu) << 4) | 5u);
    }
}

extern "C" __global__ void smalltide_rescue_wait_and_patch(
    uint32_t* __restrict__ slot_table,
    const uint32_t* __restrict__ flag,
    uint32_t ticket,
    const uint32_t* __restrict__ patch_hdr,
    const uint32_t* __restrict__ full_table,
    uint32_t total_entries,
    uint32_t* __restrict__ probe,
    uint32_t layer_id
) {
    __shared__ uint32_t s_n;
    if (threadIdx.x == 0u) {
        if (probe != nullptr) {
            st_sys_store_release(probe + 0, (ticket << 12) | ((layer_id & 0xFFu) << 4) | 2u);
        }
        while (st_sys_load_acquire(flag) < ticket) {
            st_spin_sleep();
        }
        st_sys_fence_acq_rel();
        s_n = st_sys_load_acquire(patch_hdr);
        if (probe != nullptr) {
            st_sys_store_release(probe + 0, (ticket << 12) | ((layer_id & 0xFFu) << 4) | 3u);
        }
    }
    __syncthreads();
    uint32_t n = s_n;
    if (n == 0u) {
        if (threadIdx.x == 0u && probe != nullptr) {
            st_sys_store_release(probe + 0, (ticket << 12) | ((layer_id & 0xFFu) << 4) | 4u);
        }
        return;
    }
    st_sys_fence_acq_rel();
    if (n != 0xFFFFFFFEu) {
        if (n == 0xFFFFFFFFu) {
            for (uint32_t i = threadIdx.x; i < total_entries; i += blockDim.x) {
                slot_table[i] = st_sys_load_relaxed(full_table + i);
            }
        } else {
            for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
                uint32_t idx = st_sys_load_relaxed(patch_hdr + 1u + 2u * i);
                uint32_t val = st_sys_load_relaxed(patch_hdr + 2u + 2u * i);
                if (idx < total_entries) slot_table[idx] = val;
            }
        }
    }
    if (threadIdx.x == 0u && probe != nullptr) {
        st_sys_store_relaxed(probe + 1, n);
        st_sys_store_release(probe + 0, (ticket << 12) | ((layer_id & 0xFFu) << 4) | 5u);
    }
}
