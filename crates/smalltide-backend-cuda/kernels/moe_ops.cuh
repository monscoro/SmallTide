// SmallTide CUDA (sm_120) Indirect MoE SwiGLU/SiTU & Decode Kernels
// Matches `smalltide_io::stide_pack::ExpertSlabHeader` byte-for-byte.

#pragma once

struct ExpertSlabHeaderGpu {
    float w13_outer_scale;
    float w2_outer_scale;
    uint32_t w13_weight_offset;
    uint32_t w13_scale_offset;
    uint32_t w2_weight_offset;
    uint32_t w2_scale_offset;
    uint32_t dtype_tag; // 0 = NVFP4, 1 = MXFP8, 2 = EXL3, 3 = FP8_B128 ([128, 128] f32 scales)
    uint32_t _reserved[9]; // [0]: optional w3 (up_proj) outer_scale f32 bits (0 => w13_outer_scale); [1]: bit0 = plain SwiGLU (no softcap)
};

__device__ __forceinline__ float fp8_block_scale(uint32_t tag, const uint8_t* __restrict__ s_row, uint32_t k_elem) {
    return (tag == 3u) ? reinterpret_cast<const float*>(s_row)[k_elem >> 7] : decode_ue8m0(s_row[k_elem >> 5]);
}

__device__ __forceinline__ float slab_w3_outer(const ExpertSlabHeaderGpu* hdr) {
    return (hdr->_reserved[0] != 0u) ? __uint_as_float(hdr->_reserved[0]) : hdr->w13_outer_scale;
}

__device__ __forceinline__ bool slab_plain_swiglu(const ExpertSlabHeaderGpu* hdr) {
    return (hdr->_reserved[1] & 1u) != 0u;
}

__device__ __forceinline__ float softcap_tanh(float x, float cap) {
    return (cap > 0.0f) ? (cap * tanhf(x / cap)) : x;
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Exact Inkling-2-Mini SiTU activation (beta=4.0, linear_beta=25.0):
// beta * tanh(gate / beta) * sigmoid(gate) * linear_beta * tanh(up / linear_beta)
__device__ __forceinline__ float situ_f32(float gate, float up, float gate_cap, float up_cap) {
    float g = softcap_tanh(gate, gate_cap) * sigmoid_f32(gate);
    float u = softcap_tanh(up, up_cap);
    return g * u;
}

__device__ __forceinline__ float dot_nvfp4_row_wave32(
    const float4* __restrict__ x_vec,
    const uint8_t* __restrict__ w_packed_row,
    const uint8_t* __restrict__ w_scales_row,
    uint32_t k_cols,
    uint32_t lane
) {
    uint32_t n_blocks16 = k_cols >> 4;
    const uint2* w_row = reinterpret_cast<const uint2*>(w_packed_row);
    float acc = 0.0f;
    for (uint32_t b = lane; b < n_blocks16; b += 32u) {
        uint2 w8 = w_row[b];
        float blk_scale = decode_fp8_e4m3fn(w_scales_row[b]);
        uint32_t base4 = b << 2;
        float4 x0 = x_vec[base4 + 0];
        float4 x1 = x_vec[base4 + 1];
        float4 x2 = x_vec[base4 + 2];
        float4 x3 = x_vec[base4 + 3];

        float4 ev0, od0, ev1, od1;
        e2m1x8(w8.x, ev0, od0);
        e2m1x8(w8.y, ev1, od1);
        float sub = ev0.x * x0.x;
        sub = fmaf(od0.x, x0.y, sub); sub = fmaf(ev0.y, x0.z, sub); sub = fmaf(od0.y, x0.w, sub);
        sub = fmaf(ev0.z, x1.x, sub); sub = fmaf(od0.z, x1.y, sub); sub = fmaf(ev0.w, x1.z, sub); sub = fmaf(od0.w, x1.w, sub);
        sub = fmaf(ev1.x, x2.x, sub); sub = fmaf(od1.x, x2.y, sub); sub = fmaf(ev1.y, x2.z, sub); sub = fmaf(od1.y, x2.w, sub);
        sub = fmaf(ev1.z, x3.x, sub); sub = fmaf(od1.z, x3.y, sub); sub = fmaf(ev1.w, x3.z, sub); sub = fmaf(od1.w, x3.w, sub);
        acc = fmaf(sub, blk_scale, acc);
    }
    return wave32_sum(acc);
}

__device__ __forceinline__ float dot_mxfp8_row_wave32(
    uint32_t dtype_tag,
    const float4* __restrict__ x_vec,
    const uint8_t* __restrict__ w_fp8_row,
    const uint8_t* __restrict__ w_scales_row,
    uint32_t k_cols,
    uint32_t lane
) {
    uint32_t n_blocks32 = k_cols >> 5;
    const uint4* w_vec = reinterpret_cast<const uint4*>(w_fp8_row);
    float acc = 0.0f;
    for (uint32_t b = lane; b < n_blocks32; b += 32u) {
        float blk_scale = fp8_block_scale(dtype_tag, w_scales_row, b << 5);
        uint4 wa = w_vec[b * 2u + 0u];
        uint4 wb = w_vec[b * 2u + 1u];
        uint32_t base4 = b << 3;
        float4 d0 = decode_fp8x4(wa.x), d1 = decode_fp8x4(wa.y), d2 = decode_fp8x4(wa.z), d3 = decode_fp8x4(wa.w);
        float4 d4 = decode_fp8x4(wb.x), d5 = decode_fp8x4(wb.y), d6 = decode_fp8x4(wb.z), d7 = decode_fp8x4(wb.w);
        float4 x0 = x_vec[base4 + 0], x1 = x_vec[base4 + 1], x2 = x_vec[base4 + 2], x3 = x_vec[base4 + 3];
        float4 x4 = x_vec[base4 + 4], x5 = x_vec[base4 + 5], x6 = x_vec[base4 + 6], x7 = x_vec[base4 + 7];
        float sub = 0.0f;
        sub = fmaf(d0.x, x0.x, sub); sub = fmaf(d0.y, x0.y, sub); sub = fmaf(d0.z, x0.z, sub); sub = fmaf(d0.w, x0.w, sub);
        sub = fmaf(d1.x, x1.x, sub); sub = fmaf(d1.y, x1.y, sub); sub = fmaf(d1.z, x1.z, sub); sub = fmaf(d1.w, x1.w, sub);
        sub = fmaf(d2.x, x2.x, sub); sub = fmaf(d2.y, x2.y, sub); sub = fmaf(d2.z, x2.z, sub); sub = fmaf(d2.w, x2.w, sub);
        sub = fmaf(d3.x, x3.x, sub); sub = fmaf(d3.y, x3.y, sub); sub = fmaf(d3.z, x3.z, sub); sub = fmaf(d3.w, x3.w, sub);
        sub = fmaf(d4.x, x4.x, sub); sub = fmaf(d4.y, x4.y, sub); sub = fmaf(d4.z, x4.z, sub); sub = fmaf(d4.w, x4.w, sub);
        sub = fmaf(d5.x, x5.x, sub); sub = fmaf(d5.y, x5.y, sub); sub = fmaf(d5.z, x5.z, sub); sub = fmaf(d5.w, x5.w, sub);
        sub = fmaf(d6.x, x6.x, sub); sub = fmaf(d6.y, x6.y, sub); sub = fmaf(d6.z, x6.z, sub); sub = fmaf(d6.w, x6.w, sub);
        sub = fmaf(d7.x, x7.x, sub); sub = fmaf(d7.y, x7.y, sub); sub = fmaf(d7.z, x7.z, sub); sub = fmaf(d7.w, x7.w, sub);
        acc = fmaf(sub, blk_scale, acc);
    }
    return wave32_sum(acc);
}

extern "C" __global__ void smalltide_moe_w13_swiglu_indirect(
    float* __restrict__ mid,
    const float* __restrict__ x,
    const uint8_t* __restrict__ expert_pool,
    const uint32_t* __restrict__ slot_table,
    const uint32_t* __restrict__ topk_ids,
    uint64_t slab_stride_bytes,
    uint32_t hidden_size,
    uint32_t intermediate_size,
    float gate_softcap,
    float up_softcap
) {
    uint32_t k_idx = blockIdx.y;
    uint32_t exp_id = topk_ids[k_idx];
    uint32_t slot = slot_table[exp_id];
    if (slot == 0xFFFFFFFFu) return;

    uint32_t warp_in_block = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp_in_block;
    if (row >= intermediate_size) return;

    const uint8_t* slab = expert_pool + static_cast<size_t>(slot) * static_cast<size_t>(slab_stride_bytes);
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint8_t* w13_w = slab + hdr->w13_weight_offset;
    const uint8_t* w13_s = slab + hdr->w13_scale_offset;
    const float4* x_vec = reinterpret_cast<const float4*>(x);

    float gate_val = 0.0f;
    float up_val = 0.0f;
    uint32_t gate_row = row * 2u;
    uint32_t up_row = gate_row + 1u;
    if (hdr->dtype_tag == 0u) {
        size_t w_row_stride = hidden_size >> 1;
        size_t s_row_stride = hidden_size >> 4;
        gate_val = dot_nvfp4_row_wave32(x_vec, w13_w + static_cast<size_t>(gate_row) * w_row_stride, w13_s + static_cast<size_t>(gate_row) * s_row_stride, hidden_size, lane) * hdr->w13_outer_scale;
        up_val   = dot_nvfp4_row_wave32(x_vec, w13_w + static_cast<size_t>(up_row) * w_row_stride,   w13_s + static_cast<size_t>(up_row) * s_row_stride,   hidden_size, lane) * slab_w3_outer(hdr);
    } else {
        size_t w_row_stride = hidden_size;
        size_t s_row_stride = hidden_size >> 5;
        gate_val = dot_mxfp8_row_wave32(hdr->dtype_tag, x_vec, w13_w + static_cast<size_t>(gate_row) * w_row_stride, w13_s + static_cast<size_t>(gate_row) * s_row_stride, hidden_size, lane);
        up_val   = dot_mxfp8_row_wave32(hdr->dtype_tag, x_vec, w13_w + static_cast<size_t>(up_row) * w_row_stride,   w13_s + static_cast<size_t>(up_row) * s_row_stride,   hidden_size, lane);
    }

    if (lane == 0u) {
        float gc = slab_plain_swiglu(hdr) ? 0.0f : gate_softcap;
        float uc = slab_plain_swiglu(hdr) ? 0.0f : up_softcap;
        mid[static_cast<size_t>(k_idx) * intermediate_size + row] = situ_f32(gate_val, up_val, gc, uc);
    }
}

extern "C" __global__ void smalltide_moe_w2_accum_indirect(
    float* __restrict__ out,
    const float* __restrict__ mid,
    const uint8_t* __restrict__ expert_pool,
    const uint32_t* __restrict__ slot_table,
    const uint32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    uint64_t slab_stride_bytes,
    uint32_t hidden_size,
    uint32_t intermediate_size,
    uint32_t top_k
) {
    uint32_t warp_in_block = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp_in_block;
    if (row >= hidden_size) return;

    float total_w = 0.0f;
    float exec_w = 0.0f;
    for (uint32_t k = 0u; k < top_k; ++k) {
        float w = topk_weights[k];
        total_w += w;
        if (slot_table[topk_ids[k]] != 0xFFFFFFFFu) exec_w += w;
    }
    float renorm = (exec_w > 1e-8f) ? (total_w / exec_w) : 0.0f;

    float total_out = 0.0f;
    for (uint32_t k = 0u; k < top_k; ++k) {
        uint32_t slot = slot_table[topk_ids[k]];
        if (slot == 0xFFFFFFFFu) continue;

        const uint8_t* slab = expert_pool + static_cast<size_t>(slot) * static_cast<size_t>(slab_stride_bytes);
        const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
        const uint8_t* w2_w = slab + hdr->w2_weight_offset;
        const uint8_t* w2_s = slab + hdr->w2_scale_offset;
        const float4* m_vec = reinterpret_cast<const float4*>(mid + static_cast<size_t>(k) * intermediate_size);

        float val = 0.0f;
        if (hdr->dtype_tag == 0u) {
            size_t w_row_stride = intermediate_size >> 1;
            size_t s_row_stride = intermediate_size >> 4;
            val = dot_nvfp4_row_wave32(m_vec, w2_w + static_cast<size_t>(row) * w_row_stride, w2_s + static_cast<size_t>(row) * s_row_stride, intermediate_size, lane) * hdr->w2_outer_scale;
        } else {
            size_t w_row_stride = intermediate_size;
            size_t s_row_stride = intermediate_size >> 5;
            val = dot_mxfp8_row_wave32(hdr->dtype_tag, m_vec, w2_w + static_cast<size_t>(row) * w_row_stride, w2_s + static_cast<size_t>(row) * s_row_stride, intermediate_size, lane);
        }
        total_out = fmaf(val, topk_weights[k] * renorm, total_out);
    }

    if (lane == 0u) out[row] = total_out;
}

__device__ __forceinline__ float nvfp4_chunk_dot(uint4 w, float s0, float s1, const float4* __restrict__ x8) {
    uint32_t wd[4] = {w.x, w.y, w.z, w.w};
    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        float4 xa = x8[2u * j], xb = x8[2u * j + 1u];
        float4 ev, od;
        e2m1x8(wd[j], ev, od);
        float a = ev.x * xa.x;
        a = fmaf(od.x, xa.y, a); a = fmaf(ev.y, xa.z, a); a = fmaf(od.y, xa.w, a);
        a = fmaf(ev.z, xb.x, a); a = fmaf(od.z, xb.y, a); a = fmaf(ev.w, xb.z, a); a = fmaf(od.w, xb.w, a);
        if (j < 2u) acc0 += a; else acc1 += a;
    }
    return acc0 * s0 + acc1 * s1;
}

__device__ __forceinline__ float mxfp8_chunk_dot(uint4 w, const float4* __restrict__ x4) {
    float4 a = decode_fp8x4(w.x), b = decode_fp8x4(w.y), c = decode_fp8x4(w.z), d = decode_fp8x4(w.w);
    float4 xa = x4[0], xb = x4[1], xc = x4[2], xd = x4[3];
    float s = a.x * xa.x;
    s = fmaf(a.y, xa.y, s); s = fmaf(a.z, xa.z, s); s = fmaf(a.w, xa.w, s);
    s = fmaf(b.x, xb.x, s); s = fmaf(b.y, xb.y, s); s = fmaf(b.z, xb.z, s); s = fmaf(b.w, xb.w, s);
    s = fmaf(c.x, xc.x, s); s = fmaf(c.y, xc.y, s); s = fmaf(c.z, xc.z, s); s = fmaf(c.w, xc.w, s);
    s = fmaf(d.x, xd.x, s); s = fmaf(d.y, xd.y, s); s = fmaf(d.z, xd.z, s); s = fmaf(d.w, xd.w, s);
    return s;
}

__device__ __forceinline__ float moe_row_dot(
    uint32_t dtype_tag, const uint8_t* __restrict__ w_row, const uint8_t* __restrict__ s_row,
    const float* __restrict__ x, uint32_t k_cols, uint32_t lane
) {
    float acc = 0.0f;
    const uint4* wv = reinterpret_cast<const uint4*>(w_row);
    const float4* xv = reinterpret_cast<const float4*>(x);
    if (dtype_tag == 0u) {
        uint32_t n16 = k_cols >> 5;
        const uint16_t* s16 = reinterpret_cast<const uint16_t*>(s_row);
        for (uint32_t c = lane; c < n16; c += 32u) {
            float2 sc2 = __half22float2(decode_fp8x2_half2(s16[c]));
            acc += nvfp4_chunk_dot(wv[c], sc2.x, sc2.y, xv + 8u * c);
        }
    } else {
        uint32_t n16 = k_cols >> 4;
        for (uint32_t c = lane; c < n16; c += 32u) {
            float sc = fp8_block_scale(dtype_tag, s_row, c << 4);
            acc = fmaf(mxfp8_chunk_dot(wv[c], xv + 4u * c), sc, acc);
        }
    }
    return wave32_sum(acc);
}

extern "C" __global__ void smalltide_moe_w13_decode(
    float* __restrict__ mid, const float* __restrict__ x, const uint8_t* __restrict__ pool,
    const uint32_t* __restrict__ slot_table, const uint32_t* __restrict__ topk_ids,
    uint64_t slab_stride, uint32_t hidden, uint32_t inter, float gate_cap, float up_cap
) {
    uint32_t k = blockIdx.y;
    uint32_t slot = slot_table[topk_ids[k]];
    if (slot == 0xFFFFFFFFu) return;
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    uint32_t r = blockIdx.x * (blockDim.x >> 5) + warp;
    if (r >= inter) return;
    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint8_t* w = slab + hdr->w13_weight_offset;
    const uint8_t* sc = slab + hdr->w13_scale_offset;
    size_t wrow = (hdr->dtype_tag == 0u) ? (hidden >> 1) : hidden;
    size_t srow = (hdr->dtype_tag == 0u) ? (hidden >> 4) : (hidden >> 5);
    float g = moe_row_dot(hdr->dtype_tag, w + (2u * r) * wrow, sc + (2u * r) * srow, x, hidden, lane);
    float u = moe_row_dot(hdr->dtype_tag, w + (2u * r + 1u) * wrow, sc + (2u * r + 1u) * srow, x, hidden, lane);
    if (hdr->dtype_tag == 0u) { g *= hdr->w13_outer_scale; u *= slab_w3_outer(hdr); }
    if (lane == 0u) {
        float gc = slab_plain_swiglu(hdr) ? 0.0f : gate_cap;
        float uc = slab_plain_swiglu(hdr) ? 0.0f : up_cap;
        mid[static_cast<size_t>(k) * inter + r] = situ_f32(g, u, gc, uc);
    }
}

extern "C" __global__ void smalltide_moe_w2_decode(
    float* __restrict__ tmp, const float* __restrict__ mid, const uint8_t* __restrict__ pool,
    const uint32_t* __restrict__ slot_table, const uint32_t* __restrict__ topk_ids,
    uint64_t slab_stride, uint32_t hidden, uint32_t inter
) {
    uint32_t k = blockIdx.y;
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    uint32_t h = blockIdx.x * (blockDim.x >> 5) + warp;
    if (h >= hidden) return;
    uint32_t slot = slot_table[topk_ids[k]];
    if (slot == 0xFFFFFFFFu) {
        if (lane == 0u) tmp[static_cast<size_t>(k) * hidden + h] = 0.0f;
        return;
    }
    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint8_t* w = slab + hdr->w2_weight_offset;
    const uint8_t* sc = slab + hdr->w2_scale_offset;
    size_t wrow = (hdr->dtype_tag == 0u) ? (inter >> 1) : inter;
    size_t srow = (hdr->dtype_tag == 0u) ? (inter >> 4) : (inter >> 5);
    float v = moe_row_dot(hdr->dtype_tag, w + h * wrow, sc + h * srow, mid + static_cast<size_t>(k) * inter, inter, lane);
    if (hdr->dtype_tag == 0u) v *= hdr->w2_outer_scale;
    if (lane == 0u) tmp[static_cast<size_t>(k) * hidden + h] = v;
}

// Wave 3.3: Blackwell 256-bit EFL2 NVFP4 MoE decode kernels (`st_ld_efl2_256` + `st_pdl_wait()` + SMEM x/mid).
// `w13`: Grid (ceil(inter / 8), top_k, 1), Block 256 (8 warps = 8 inter rows).
// For hidden=2048 NVFP4: wrow=1024B -> 32 lanes x 32B (1 instr/row!) + uint32_t scales (4 FP8 scales/lane).
extern "C" __global__ __launch_bounds__(256, 2) void smalltide_moe_w13_nvfp4_decode_efl2(
    float* __restrict__ mid, const float* __restrict__ x, const uint8_t* __restrict__ pool,
    const uint32_t* __restrict__ slot_table, const uint32_t* __restrict__ topk_ids,
    uint64_t slab_stride, uint32_t hidden, uint32_t inter, float gate_cap, float up_cap
) {
    __shared__ __align__(16) float4 s_x[512]; // 8 KiB, covers hidden <= 2048
    st_pdl_wait();
    uint32_t k = blockIdx.y;
    uint32_t slot = slot_table[topk_ids[k]];
    if (slot == 0xFFFFFFFFu) return;
    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint8_t* w = slab + hdr->w13_weight_offset;
    const uint8_t* sc = slab + hdr->w13_scale_offset;
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    uint32_t r = blockIdx.x * 8u + warp;

    if (hdr->dtype_tag == 0u && hidden == 2048u && ((reinterpret_cast<uintptr_t>(w) & 31u) == 0u)) {
        // Pipeline gate+up weight EFL2 loads RIGHT ALONGSIDE cooperative s_x load before __syncthreads()!
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        uint4 g_lo = zero4, g_hi = zero4, u_lo = zero4, u_hi = zero4;
        uint32_t g_sc = 0u, u_sc = 0u;
        if (r < inter) {
            const uint8_t* gw = w + static_cast<size_t>(2u * r) * 1024u;
            const uint8_t* uw = gw + 1024u;
            st_ld_efl2_256(gw + (lane << 5), g_lo, g_hi);
            st_ld_efl2_256(uw + (lane << 5), u_lo, u_hi);
            g_sc = __ldg(reinterpret_cast<const uint32_t*>(sc + static_cast<size_t>(2u * r) * 128u) + lane);
            u_sc = __ldg(reinterpret_cast<const uint32_t*>(sc + static_cast<size_t>(2u * r + 1u) * 128u) + lane);
        }
        const float4* xv = reinterpret_cast<const float4*>(x);
        s_x[threadIdx.x] = __ldg(xv + threadIdx.x);
        s_x[threadIdx.x + 256u] = __ldg(xv + threadIdx.x + 256u);
        __syncthreads();
        if (r >= inter) return;
        const float4* xs = s_x + (lane << 4);
        float g = 0.0f, u = 0.0f;
        {
            float2 gs0 = __half22float2(decode_fp8x2_half2(static_cast<uint16_t>(g_sc & 0xFFFFu)));
            float2 us0 = __half22float2(decode_fp8x2_half2(static_cast<uint16_t>(u_sc & 0xFFFFu)));
            g = nvfp4_chunk_dot(g_lo, gs0.x, gs0.y, xs);
            u = nvfp4_chunk_dot(u_lo, us0.x, us0.y, xs);
        }
        {
            float2 gs1 = __half22float2(decode_fp8x2_half2(static_cast<uint16_t>(g_sc >> 16)));
            float2 us1 = __half22float2(decode_fp8x2_half2(static_cast<uint16_t>(u_sc >> 16)));
            g += nvfp4_chunk_dot(g_hi, gs1.x, gs1.y, xs + 8u);
            u += nvfp4_chunk_dot(u_hi, us1.x, us1.y, xs + 8u);
        }
        g = wave32_sum(g) * hdr->w13_outer_scale;
        u = wave32_sum(u) * slab_w3_outer(hdr);
        if (lane == 0u) {
            float gc = slab_plain_swiglu(hdr) ? 0.0f : gate_cap;
            float uc = slab_plain_swiglu(hdr) ? 0.0f : up_cap;
            mid[static_cast<size_t>(k) * inter + r] = situ_f32(g, u, gc, uc);
        }
        return;
    }
    if (r >= inter) return;
    size_t wrow = (hdr->dtype_tag == 0u) ? (hidden >> 1) : hidden;
    size_t srow = (hdr->dtype_tag == 0u) ? (hidden >> 4) : (hidden >> 5);
    float g = moe_row_dot(hdr->dtype_tag, w + (2u * r) * wrow, sc + (2u * r) * srow, x, hidden, lane);
    float u = moe_row_dot(hdr->dtype_tag, w + (2u * r + 1u) * wrow, sc + (2u * r + 1u) * srow, x, hidden, lane);
    if (hdr->dtype_tag == 0u) { g *= hdr->w13_outer_scale; u *= slab_w3_outer(hdr); }
    if (lane == 0u) {
        float gc = slab_plain_swiglu(hdr) ? 0.0f : gate_cap;
        float uc = slab_plain_swiglu(hdr) ? 0.0f : up_cap;
        mid[static_cast<size_t>(k) * inter + r] = situ_f32(g, u, gc, uc);
    }
}

// `w2`: 8-lane sub-warps (4 rows/warp x 8 warps = 32 output rows/block)!
// Grid: (ceil(hidden / 32), top_k, 1), Block: 256.
// For inter=512 NVFP4: wrow=256B -> 8 lanes x 32B (1 instr/row, 100% lanes active, 3 shuffles!).
extern "C" __global__ __launch_bounds__(256, 4) void smalltide_moe_w2_nvfp4_decode_efl2(
    float* __restrict__ tmp, const float* __restrict__ mid, const uint8_t* __restrict__ pool,
    const uint32_t* __restrict__ slot_table, const uint32_t* __restrict__ topk_ids,
    uint64_t slab_stride, uint32_t hidden, uint32_t inter
) {
    __shared__ __align__(16) float4 s_mid[128]; // 2 KiB, covers inter <= 512
    st_pdl_wait();
    uint32_t k = blockIdx.y;
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    uint32_t sub_r = lane >> 3;   // 0..3 -> 4 rows per warp
    uint32_t sub_l = lane & 7u;   // 0..7 -> 8 lanes x 32B = 256B (complete inter=512 row!)
    uint32_t h = (blockIdx.x * 8u + warp) * 4u + sub_r;
    uint32_t slot = slot_table[topk_ids[k]];
    if (slot == 0xFFFFFFFFu) {
        if (sub_l == 0u && h < hidden) tmp[static_cast<size_t>(k) * hidden + h] = 0.0f;
        return;
    }
    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint8_t* w = slab + hdr->w2_weight_offset;
    const uint8_t* sc = slab + hdr->w2_scale_offset;

    if (hdr->dtype_tag == 0u && inter == 512u && ((reinterpret_cast<uintptr_t>(w) & 31u) == 0u)) {
        uint4 w_lo = make_uint4(0u, 0u, 0u, 0u), w_hi = make_uint4(0u, 0u, 0u, 0u);
        uint32_t w_sc = 0u;
        if (h < hidden) {
            st_ld_efl2_256(w + static_cast<size_t>(h) * 256u + (sub_l << 5), w_lo, w_hi);
            w_sc = __ldg(reinterpret_cast<const uint32_t*>(sc + static_cast<size_t>(h) * 32u) + sub_l);
        }
        if (threadIdx.x < 128u) {
            s_mid[threadIdx.x] = __ldg(reinterpret_cast<const float4*>(mid + static_cast<size_t>(k) * 512u) + threadIdx.x);
        }
        __syncthreads();
        if (h >= hidden) return;
        const float4* ms = s_mid + (sub_l << 4);
        float2 s0 = __half22float2(decode_fp8x2_half2(static_cast<uint16_t>(w_sc & 0xFFFFu)));
        float2 s1 = __half22float2(decode_fp8x2_half2(static_cast<uint16_t>(w_sc >> 16)));
        float acc = nvfp4_chunk_dot(w_lo, s0.x, s0.y, ms) + nvfp4_chunk_dot(w_hi, s1.x, s1.y, ms + 8u);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
        if (sub_l == 0u) tmp[static_cast<size_t>(k) * hidden + h] = acc * hdr->w2_outer_scale;
        return;
    }
    // Generic fallback: run 4 rows sequentially per warp.
    size_t wrow = (hdr->dtype_tag == 0u) ? (inter >> 1) : inter;
    size_t srow = (hdr->dtype_tag == 0u) ? (inter >> 4) : (inter >> 5);
    uint32_t h0 = (blockIdx.x * 8u + warp) * 4u;
    for (uint32_t rr = 0u; rr < 4u; ++rr) {
        uint32_t hr = h0 + rr;
        if (hr >= hidden) break;
        float v = moe_row_dot(hdr->dtype_tag, w + hr * wrow, sc + hr * srow, mid + static_cast<size_t>(k) * inter, inter, lane);
        if (hdr->dtype_tag == 0u) v *= hdr->w2_outer_scale;
        if (lane == 0u) tmp[static_cast<size_t>(k) * hidden + hr] = v;
    }
}

extern "C" __global__ void smalltide_moe_post_decode(
    float* __restrict__ out, const float* __restrict__ tmp, const uint32_t* __restrict__ slot_table,
    const uint32_t* __restrict__ topk_ids, const float* __restrict__ topk_w, uint32_t top_k,
    float* __restrict__ sconv_state, const float* __restrict__ sconv_w, const float* __restrict__ residual,
    uint32_t hidden
) {
    uint32_t h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= hidden) return;
    float tot = 0.0f, ex = 0.0f;
    for (uint32_t k = 0u; k < top_k; ++k) {
        float w = topk_w[k];
        tot += w;
        if (slot_table[topk_ids[k]] != 0xFFFFFFFFu) ex += w;
    }
    float renorm = (ex > 1e-8f) ? (tot / ex) : 0.0f;
    float acc = 0.0f;
    for (uint32_t k = 0u; k < top_k; ++k) {
        if (slot_table[topk_ids[k]] != 0xFFFFFFFFu) acc = fmaf(topk_w[k] * renorm, tmp[static_cast<size_t>(k) * hidden + h], acc);
    }
    if (sconv_state != nullptr) {
        float s0 = sconv_state[h], s1 = sconv_state[hidden + h], s2 = sconv_state[2u * hidden + h];
        const float4 w = reinterpret_cast<const float4*>(sconv_w)[h];
        float y = fmaf(s0, w.x, fmaf(s1, w.y, fmaf(s2, w.z, acc * w.w)));
        y = (acc + y) * 0.4472135954999579f;
        sconv_state[h] = s1; sconv_state[hidden + h] = s2; sconv_state[2u * hidden + h] = acc;
        out[h] = residual[h] + y;
    } else {
        out[h] = acc;
    }
}

#define ST_MOE3_ROWS_PER_BLOCK 32u
#define ST_MOE3_MAX_K 2304u

struct MoeBlockCtx {
    const uint8_t* w;
    const uint8_t* sc;
    float outer;
    float outer_u;
    uint32_t tag;
    uint32_t valid;
    uint32_t plain_swiglu;
};

__device__ __forceinline__ void moe3_resolve(
    MoeBlockCtx* ctx, const uint8_t* __restrict__ pool,
    const uint32_t* __restrict__ slot_table, const uint32_t* __restrict__ topk_ids, uint32_t k,
    uint64_t slab_stride, bool w13
) {
    if (threadIdx.x == 0u) {
        uint32_t slot = slot_table[topk_ids[k]];
        ctx->valid = (slot != 0xFFFFFFFFu) ? 1u : 0u;
        if (slot != 0xFFFFFFFFu) {
            const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
            const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
            ctx->w = slab + (w13 ? hdr->w13_weight_offset : hdr->w2_weight_offset);
            ctx->sc = slab + (w13 ? hdr->w13_scale_offset : hdr->w2_scale_offset);
            ctx->tag = hdr->dtype_tag;
            ctx->outer = (hdr->dtype_tag == 0u) ? (w13 ? hdr->w13_outer_scale : hdr->w2_outer_scale) : 1.0f;
            ctx->outer_u = (hdr->dtype_tag == 0u && w13) ? slab_w3_outer(hdr) : ctx->outer;
            ctx->plain_swiglu = slab_plain_swiglu(hdr) ? 1u : 0u;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void moe3_row_dot2(
    uint32_t tag, const uint8_t* __restrict__ wa, const uint8_t* __restrict__ sa,
    const uint8_t* __restrict__ wb, const uint8_t* __restrict__ sb,
    const float* __restrict__ x, uint32_t k_cols, uint32_t lane, float* oa, float* ob
) {
    float acc_a = 0.0f, acc_b = 0.0f;
    const uint4* va = reinterpret_cast<const uint4*>(wa);
    const uint4* vb = reinterpret_cast<const uint4*>(wb);
    const float4* xv = reinterpret_cast<const float4*>(x);
    if (tag == 0u) {
        uint32_t n16 = k_cols >> 5;
        for (uint32_t c = lane; c < n16; c += 32u) {
            uint4 a = va[c], b = vb[c];
            float a0 = decode_fp8_e4m3fn(sa[2u * c]), a1 = decode_fp8_e4m3fn(sa[2u * c + 1u]);
            float b0 = decode_fp8_e4m3fn(sb[2u * c]), b1 = decode_fp8_e4m3fn(sb[2u * c + 1u]);
            acc_a += nvfp4_chunk_dot(a, a0, a1, xv + 8u * c);
            acc_b += nvfp4_chunk_dot(b, b0, b1, xv + 8u * c);
        }
    } else {
        uint32_t n16 = k_cols >> 4;
        for (uint32_t c = lane; c < n16; c += 32u) {
            uint4 a = va[c], b = vb[c];
            float sa_ = fp8_block_scale(tag, sa, c << 4), sb_ = fp8_block_scale(tag, sb, c << 4);
            acc_a = fmaf(mxfp8_chunk_dot(a, xv + 4u * c), sa_, acc_a);
            acc_b = fmaf(mxfp8_chunk_dot(b, xv + 4u * c), sb_, acc_b);
        }
    }
    *oa = wave32_sum(acc_a);
    *ob = wave32_sum(acc_b);
}

extern "C" __global__ void smalltide_moe_w13_decode3(
    float* __restrict__ mid, const float* __restrict__ x, const uint8_t* __restrict__ pool,
    const uint32_t* __restrict__ slot_table, const uint32_t* __restrict__ topk_ids,
    uint64_t slab_stride, uint32_t hidden, uint32_t inter, float gate_cap, float up_cap
) {
    __shared__ MoeBlockCtx ctx;
    __shared__ float4 sx4[ST_MOE3_MAX_K / 4];
    uint32_t k = blockIdx.y;
    for (uint32_t i = threadIdx.x; i < (hidden >> 2); i += blockDim.x) sx4[i] = reinterpret_cast<const float4*>(x)[i];
    moe3_resolve(&ctx, pool, slot_table, topk_ids, k, slab_stride, true);
    if (ctx.valid == 0u) return;
    const float* xs = reinterpret_cast<const float*>(sx4);
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    size_t wrow = (ctx.tag == 0u) ? (hidden >> 1) : hidden;
    size_t srow = (ctx.tag == 0u) ? (hidden >> 4) : (hidden >> 5);
    uint32_t r0 = blockIdx.x * ST_MOE3_ROWS_PER_BLOCK + warp * 4u;
    for (uint32_t rr = 0u; rr < 4u; ++rr) {
        uint32_t r = r0 + rr;
        if (r >= inter) break;
        float g, u;
        moe3_row_dot2(ctx.tag, ctx.w + (2u * r) * wrow, ctx.sc + (2u * r) * srow,
                      ctx.w + (2u * r + 1u) * wrow, ctx.sc + (2u * r + 1u) * srow, xs, hidden, lane, &g, &u);
        if (lane == 0u) {
            float gc = ctx.plain_swiglu ? 0.0f : gate_cap;
            float uc = ctx.plain_swiglu ? 0.0f : up_cap;
            mid[static_cast<size_t>(k) * inter + r] = situ_f32(g * ctx.outer, u * ctx.outer_u, gc, uc);
        }
    }
}

extern "C" __global__ void smalltide_moe_w2_decode3(
    float* __restrict__ tmp, const float* __restrict__ mid, const uint8_t* __restrict__ pool,
    const uint32_t* __restrict__ slot_table, const uint32_t* __restrict__ topk_ids,
    uint64_t slab_stride, uint32_t hidden, uint32_t inter
) {
    __shared__ MoeBlockCtx ctx;
    __shared__ float4 sm4[ST_MOE3_MAX_K / 4];
    uint32_t k = blockIdx.y;
    {
        const float4* src = reinterpret_cast<const float4*>(mid + static_cast<size_t>(k) * inter);
        for (uint32_t i = threadIdx.x; i < (inter >> 2); i += blockDim.x) sm4[i] = src[i];
    }
    moe3_resolve(&ctx, pool, slot_table, topk_ids, k, slab_stride, false);
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    uint32_t h0 = blockIdx.x * ST_MOE3_ROWS_PER_BLOCK + warp * 4u;
    if (ctx.valid == 0u) {
        for (uint32_t i = lane; i < 4u; i += 32u) {
            if (h0 + i < hidden) tmp[static_cast<size_t>(k) * hidden + h0 + i] = 0.0f;
        }
        return;
    }
    size_t wrow = (ctx.tag == 0u) ? (inter >> 1) : inter;
    size_t srow = (ctx.tag == 0u) ? (inter >> 4) : (inter >> 5);
    const float* m = reinterpret_cast<const float*>(sm4);
    for (uint32_t hh = 0u; hh < 4u; hh += 2u) {
        uint32_t h = h0 + hh;
        if (h >= hidden) break;
        uint32_t h2 = (h + 1u < hidden) ? h + 1u : h;
        float a, b2;
        moe3_row_dot2(ctx.tag, ctx.w + h * wrow, ctx.sc + h * srow, ctx.w + h2 * wrow, ctx.sc + h2 * srow,
                      m, inter, lane, &a, &b2);
        if (lane == 0u) {
            tmp[static_cast<size_t>(k) * hidden + h] = a * ctx.outer;
            if (h + 1u < hidden) tmp[static_cast<size_t>(k) * hidden + h + 1u] = b2 * ctx.outer;
        }
    }
}

#define MOE_MAXR 8

__device__ __forceinline__ uint32_t moe_rows_members(
    const uint32_t* __restrict__ route, uint32_t rows, uint32_t p, uint32_t* members
) {
    uint32_t e = route[(p >> 3) * 16u + (p & 7u)];
    for (uint32_t q = 0u; q < p; ++q) {
        if (route[(q >> 3) * 16u + (q & 7u)] == e) return 0u;
    }
    uint32_t n = 0u;
    for (uint32_t q = p; q < rows * 8u; ++q) {
        if (route[(q >> 3) * 16u + (q & 7u)] == e) members[n++] = q;
    }
    return n;
}

__device__ __forceinline__ void moe_row_dot_rows(
    uint32_t dtype_tag, const uint8_t* __restrict__ w_row, const uint8_t* __restrict__ s_row,
    const float* __restrict__ xs, size_t x_stride, const uint32_t* xrow,
    uint32_t nr, uint32_t k_cols, uint32_t lane, float* out
) {
    float acc[MOE_MAXR];
    #pragma unroll
    for (uint32_t i = 0u; i < MOE_MAXR; ++i) acc[i] = 0.0f;
    const uint4* wv = reinterpret_cast<const uint4*>(w_row);
    if (dtype_tag == 0u) {
        uint32_t n16 = k_cols >> 5;
        for (uint32_t c = lane; c < n16; c += 32u) {
            float s0 = decode_fp8_e4m3fn(s_row[2u * c]);
            float s1 = decode_fp8_e4m3fn(s_row[2u * c + 1u]);
            uint4 w = wv[c];
            uint32_t wd[4] = {w.x, w.y, w.z, w.w};
            float4 ev[4], od[4];
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) e2m1x8(wd[j], ev[j], od[j]);
            #pragma unroll
            for (uint32_t i = 0u; i < MOE_MAXR; ++i) {
                if (i < nr) {
                    const float4* x8 = reinterpret_cast<const float4*>(xs + static_cast<size_t>(xrow[i]) * x_stride) + 8u * c;
                    float a0 = 0.0f, a1 = 0.0f;
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        float4 xa = x8[2u * j], xb = x8[2u * j + 1u];
                        float a = ev[j].x * xa.x;
                        a = fmaf(od[j].x, xa.y, a); a = fmaf(ev[j].y, xa.z, a); a = fmaf(od[j].y, xa.w, a);
                        a = fmaf(ev[j].z, xb.x, a); a = fmaf(od[j].z, xb.y, a); a = fmaf(ev[j].w, xb.z, a); a = fmaf(od[j].w, xb.w, a);
                        if (j < 2u) a0 += a; else a1 += a;
                    }
                    acc[i] += a0 * s0 + a1 * s1;
                }
            }
        }
    } else {
        uint32_t n16 = k_cols >> 4;
        for (uint32_t c = lane; c < n16; c += 32u) {
            float sc = fp8_block_scale(dtype_tag, s_row, c << 4);
            uint4 w = wv[c];
            float4 a = decode_fp8x4(w.x), b = decode_fp8x4(w.y), cc = decode_fp8x4(w.z), d = decode_fp8x4(w.w);
            #pragma unroll
            for (uint32_t i = 0u; i < MOE_MAXR; ++i) {
                if (i < nr) {
                    const float4* x4 = reinterpret_cast<const float4*>(xs + static_cast<size_t>(xrow[i]) * x_stride) + 4u * c;
                    float4 xa = x4[0], xb = x4[1], xc = x4[2], xd = x4[3];
                    float s = a.x * xa.x;
                    s = fmaf(a.y, xa.y, s); s = fmaf(a.z, xa.z, s); s = fmaf(a.w, xa.w, s);
                    s = fmaf(b.x, xb.x, s); s = fmaf(b.y, xb.y, s); s = fmaf(b.z, xb.z, s); s = fmaf(b.w, xb.w, s);
                    s = fmaf(cc.x, xc.x, s); s = fmaf(cc.y, xc.y, s); s = fmaf(cc.z, xc.z, s); s = fmaf(cc.w, xc.w, s);
                    s = fmaf(d.x, xd.x, s); s = fmaf(d.y, xd.y, s); s = fmaf(d.z, xd.z, s); s = fmaf(d.w, xd.w, s);
                    acc[i] = fmaf(s, sc, acc[i]);
                }
            }
        }
    }
    #pragma unroll
    for (uint32_t i = 0u; i < MOE_MAXR; ++i) {
        if (i < nr) out[i] = wave32_sum(acc[i]);
    }
}

extern "C" __global__ void smalltide_moe_w13_rows(
    float* __restrict__ mid, const float* __restrict__ x, const uint8_t* __restrict__ pool,
    const uint32_t* __restrict__ slot_table, const uint32_t* __restrict__ route, uint32_t rows,
    uint64_t slab_stride, uint32_t hidden, uint32_t inter, float gate_cap, float up_cap
) {
    uint32_t p = blockIdx.y;
    uint32_t members[MOE_MAXR];
    uint32_t nr = moe_rows_members(route, rows, p, members);
    if (nr == 0u) return;
    uint32_t slot = slot_table[route[(p >> 3) * 16u + (p & 7u)]];
    if (slot == 0xFFFFFFFFu) return;
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    uint32_t r = blockIdx.x * (blockDim.x >> 5) + warp;
    if (r >= inter) return;
    uint32_t xrow[MOE_MAXR];
    #pragma unroll
    for (uint32_t i = 0u; i < MOE_MAXR; ++i) xrow[i] = (i < nr) ? (members[i] >> 3) : 0u;
    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint8_t* w = slab + hdr->w13_weight_offset;
    const uint8_t* sc = slab + hdr->w13_scale_offset;
    size_t wrow = (hdr->dtype_tag == 0u) ? (hidden >> 1) : hidden;
    size_t srow = (hdr->dtype_tag == 0u) ? (hidden >> 4) : (hidden >> 5);
    float g[MOE_MAXR], u[MOE_MAXR];
    moe_row_dot_rows(hdr->dtype_tag, w + (2u * r) * wrow, sc + (2u * r) * srow, x, hidden, xrow, nr, hidden, lane, g);
    moe_row_dot_rows(hdr->dtype_tag, w + (2u * r + 1u) * wrow, sc + (2u * r + 1u) * srow, x, hidden, xrow, nr, hidden, lane, u);
    if (lane == 0u) {
        float os = (hdr->dtype_tag == 0u) ? hdr->w13_outer_scale : 1.0f;
        float osu = (hdr->dtype_tag == 0u) ? slab_w3_outer(hdr) : 1.0f;
        float gc = slab_plain_swiglu(hdr) ? 0.0f : gate_cap;
        float uc = slab_plain_swiglu(hdr) ? 0.0f : up_cap;
        #pragma unroll
        for (uint32_t i = 0u; i < MOE_MAXR; ++i) {
            if (i < nr) mid[static_cast<size_t>(members[i]) * inter + r] = situ_f32(g[i] * os, u[i] * osu, gc, uc);
        }
    }
}

extern "C" __global__ void smalltide_moe_w2_rows(
    float* __restrict__ tmp, const float* __restrict__ mid, const uint8_t* __restrict__ pool,
    const uint32_t* __restrict__ slot_table, const uint32_t* __restrict__ route, uint32_t rows,
    uint64_t slab_stride, uint32_t hidden, uint32_t inter
) {
    uint32_t p = blockIdx.y;
    uint32_t members[MOE_MAXR];
    uint32_t nr = moe_rows_members(route, rows, p, members);
    if (nr == 0u) return;
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    uint32_t hh = blockIdx.x * (blockDim.x >> 5) + warp;
    if (hh >= hidden) return;
    uint32_t slot = slot_table[route[(p >> 3) * 16u + (p & 7u)]];
    if (slot == 0xFFFFFFFFu) {
        if (lane == 0u) {
            #pragma unroll
            for (uint32_t i = 0u; i < MOE_MAXR; ++i) {
                if (i < nr) tmp[static_cast<size_t>(members[i]) * hidden + hh] = 0.0f;
            }
        }
        return;
    }
    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint8_t* w = slab + hdr->w2_weight_offset;
    const uint8_t* sc = slab + hdr->w2_scale_offset;
    size_t wrow = (hdr->dtype_tag == 0u) ? (inter >> 1) : inter;
    size_t srow = (hdr->dtype_tag == 0u) ? (inter >> 4) : (inter >> 5);
    float v[MOE_MAXR];
    moe_row_dot_rows(hdr->dtype_tag, w + hh * wrow, sc + hh * srow, mid, inter, members, nr, inter, lane, v);
    if (lane == 0u) {
        float os = (hdr->dtype_tag == 0u) ? hdr->w2_outer_scale : 1.0f;
        #pragma unroll
        for (uint32_t i = 0u; i < MOE_MAXR; ++i) {
            if (i < nr) tmp[static_cast<size_t>(members[i]) * hidden + hh] = v[i] * os;
        }
    }
}
