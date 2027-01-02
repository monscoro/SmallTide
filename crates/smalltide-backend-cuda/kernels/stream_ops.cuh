// Weight-streaming GEMV for a few rows (decode, draft-verify passes) over BF16 weights.
//
// With at most 8 activation rows a projection is bound by reading its weights once, and on this
// card how they are read decides the speed: a warp load whose 32 lanes read 512 contiguous bytes
// runs at the DRAM limit (~1.6 TB/s measured on an RTX PRO 6000), one whose lanes read from 16 or
// more separate places at a third of it. The tensor-core kernels read 8 or 16 weight rows per
// load (that is what an mma fragment is) and wait for each load before issuing the next.
//
// Here a warp owns whole output rows: a load covers 256 consecutive weights of ONE row, 4 loads
// are issued before the first is used, and every lane multiplies its 8 weights by the rows'
// activations (rounded to BF16 like the tensor-core path's operands, f32 accumulate).
// Included from smalltide_cuda.cu after GemvMultiArgs.

#pragma once

#define GS_WARPS 4u // warps per block
#define GS_RPW 4u   // output rows a warp streams, one after another
#define GS_AHEAD 4u // weight loads in flight per warp

__device__ __forceinline__ float st_round_bf16(float v) {
    return __uint_as_float(static_cast<uint32_t>(f32_to_bf16_rne(v)) << 16);
}

// All segments BF16 (`is_f32 == 2`), k_cols a multiple of 8, 1 <= m_rows <= 8.
// Grid (ceil(total_rows / (GS_WARPS * GS_RPW))), block GS_WARPS * 32.
extern "C" __global__ void smalltide_gemv_multi_bf16_stream(GemvMultiArgs a, uint32_t m_rows) {
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    for (uint32_t i = 0u; i < GS_RPW; ++i) {
        uint32_t grow = (blockIdx.x * GS_WARPS + warp) * GS_RPW + i;
        if (grow >= a.total_rows) return;
        uint32_t si = 0u;
        #pragma unroll
        for (uint32_t s = 1u; s < 8u; ++s) {
            if (s < a.n_seg && grow >= a.seg[s].row_start) si = s;
        }
        const GemvSeg sg = a.seg[si];
        const uint32_t row = grow - sg.row_start, k_cols = sg.k_cols;
        const uint4* w = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(sg.w) + static_cast<size_t>(row) * k_cols);
        const float* x = reinterpret_cast<const float*>(sg.x);
        const uint32_t n_chunks = (k_cols + 255u) >> 8;
        float acc[8];
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) acc[r] = 0.0f;
        for (uint32_t c0 = 0u; c0 < n_chunks; c0 += GS_AHEAD) {
            uint4 wv[GS_AHEAD];
            #pragma unroll
            for (uint32_t j = 0u; j < GS_AHEAD; ++j) {
                uint32_t k = ((c0 + j) << 8) + (lane << 3);
                wv[j] = (k < k_cols) ? w[k >> 3] : make_uint4(0u, 0u, 0u, 0u);
            }
            #pragma unroll
            for (uint32_t j = 0u; j < GS_AHEAD; ++j) {
                if (c0 + j >= n_chunks) break;
                const uint32_t k = ((c0 + j) << 8) + (lane << 3);
                const bool ok = k < k_cols;
                const float w0 = __uint_as_float((wv[j].x & 0xFFFFu) << 16), w1 = __uint_as_float(wv[j].x & 0xFFFF0000u);
                const float w2 = __uint_as_float((wv[j].y & 0xFFFFu) << 16), w3 = __uint_as_float(wv[j].y & 0xFFFF0000u);
                const float w4 = __uint_as_float((wv[j].z & 0xFFFFu) << 16), w5 = __uint_as_float(wv[j].z & 0xFFFF0000u);
                const float w6 = __uint_as_float((wv[j].w & 0xFFFFu) << 16), w7 = __uint_as_float(wv[j].w & 0xFFFF0000u);
                #pragma unroll
                for (uint32_t r = 0u; r < 8u; ++r) {
                    if (r < m_rows) {
                        const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * k_cols + (ok ? k : 0u));
                        float4 x0 = xp[0], x1 = xp[1];
                        float s = acc[r];
                        s = fmaf(w0, st_round_bf16(x0.x), s); s = fmaf(w1, st_round_bf16(x0.y), s);
                        s = fmaf(w2, st_round_bf16(x0.z), s); s = fmaf(w3, st_round_bf16(x0.w), s);
                        s = fmaf(w4, st_round_bf16(x1.x), s); s = fmaf(w5, st_round_bf16(x1.y), s);
                        s = fmaf(w6, st_round_bf16(x1.z), s); s = fmaf(w7, st_round_bf16(x1.w), s);
                        acc[r] = s; // lanes past k_cols hold zero weights
                    }
                }
            }
        }
        float* y = reinterpret_cast<float*>(sg.y);
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            if (r < m_rows) {
                float s = wave32_sum(acc[r]);
                if (lane == 0u) y[static_cast<size_t>(r) * sg.n_rows + row] = s;
            }
        }
    }
}

// The same on the BF16 tensor cores. An m16n8k16 mma sums 16 products per (row, output); which
// input each of its 16 slots stands for is free as long as both operands agree. Lane t of a
// weight row's quad loads the row's bytes [16 t, 16 t + 16) of a 32-input span (8 consecutive
// BF16 weights, so a warp load is 8 runs of 64 contiguous bytes: still at the DRAM limit) and
// uses the first four as its fragment of one mma and the last four as its fragment of a second;
// the activations' lane t then needs inputs 8 t .. 8 t + 7 of the span, one contiguous 32-byte
// load. Two mma per load, 8 output rows per warp, 4 accumulator registers.
//
// All segments BF16, k_cols a multiple of 32, every segment's n_rows but the last a multiple of 8,
// 1 <= m_rows <= 16. Grid (ceil(total_rows / (8 * GM_WARPS))), block GM_WARPS * 32.
#define GM_WARPS 4u
#ifndef GM_AHEAD
#define GM_AHEAD 18u // 32-input spans whose weights are in flight (cold weights: 8 -> 1.04, 18 -> 1.13 TB/s)
#endif
extern "C" __global__ void smalltide_gemv_multi_bf16_mstream(GemvMultiArgs a, uint32_t m_rows) {
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u;
    const uint32_t grow0 = (blockIdx.x * GM_WARPS + warp) * 8u;
    if (grow0 >= a.total_rows) return;
    uint32_t si = 0u;
    #pragma unroll
    for (uint32_t s = 1u; s < 8u; ++s) {
        if (s < a.n_seg && grow0 >= a.seg[s].row_start) si = s;
    }
    const GemvSeg sg = a.seg[si];
    const uint32_t k_cols = sg.k_cols, n0 = grow0 - sg.row_start;
    const bool n_ok = n0 + g < sg.n_rows;
    const uint4* w = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(sg.w) + static_cast<size_t>(n_ok ? n0 + g : 0u) * k_cols) + t;
    const bool r_lo = g < m_rows, r_hi = g + 8u < m_rows;
    const float4* x_lo = reinterpret_cast<const float4*>(sg.x + static_cast<size_t>(r_lo ? g : 0u) * k_cols) + 2u * t;
    const float4* x_hi = reinterpret_cast<const float4*>(sg.x + static_cast<size_t>(r_hi ? g + 8u : 0u) * k_cols) + 2u * t;
    const uint32_t spans = k_cols >> 5;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    for (uint32_t s0 = 0u; s0 < spans; s0 += GM_AHEAD) {
        uint4 wv[GM_AHEAD];
        #pragma unroll
        for (uint32_t j = 0u; j < GM_AHEAD; ++j) wv[j] = (s0 + j < spans) ? w[(s0 + j) << 2] : make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll
        for (uint32_t j = 0u; j < GM_AHEAD; ++j) {
            if (s0 + j >= spans) break;
            float4 xa = x_lo[(s0 + j) << 3], xb = x_lo[((s0 + j) << 3) + 1u];
            uint32_t a0 = pack_bf16x2_rne(xa.x, xa.y), a2 = pack_bf16x2_rne(xa.z, xa.w);
            uint32_t e0 = pack_bf16x2_rne(xb.x, xb.y), e2 = pack_bf16x2_rne(xb.z, xb.w);
            uint32_t a1 = 0u, a3 = 0u, e1 = 0u, e3 = 0u;
            if (m_rows > 8u) {
                float4 ya = x_hi[(s0 + j) << 3], yb = x_hi[((s0 + j) << 3) + 1u];
                a1 = pack_bf16x2_rne(ya.x, ya.y); a3 = pack_bf16x2_rne(ya.z, ya.w);
                e1 = pack_bf16x2_rne(yb.x, yb.y); e3 = pack_bf16x2_rne(yb.z, yb.w);
            }
            st_mma_m16n8k16_bf16(c0, c1, c2, c3, a0, a1, a2, a3, wv[j].x, wv[j].y, c0, c1, c2, c3);
            st_mma_m16n8k16_bf16(c0, c1, c2, c3, e0, e1, e2, e3, wv[j].z, wv[j].w, c0, c1, c2, c3);
        }
    }
    // D: (row g, outputs 2t, 2t + 1) in c0, c1 and (row g + 8, same outputs) in c2, c3.
    const uint32_t n = n0 + 2u * t;
    if (r_lo) {
        float* y = sg.y + static_cast<size_t>(g) * sg.n_rows + n;
        if (n < sg.n_rows) y[0] = c0;
        if (n + 1u < sg.n_rows) y[1] = c1;
    }
    if (r_hi) {
        float* y = sg.y + static_cast<size_t>(g + 8u) * sg.n_rows + n;
        if (n < sg.n_rows) y[0] = c2;
        if (n + 1u < sg.n_rows) y[1] = c3;
    }
}

// Reads up to 8 buffers and keeps nothing: it brings weights into the cache ahead of the kernel
// that multiplies with them. A draft-verify step reads every dense matrix of the model once
// (2.7 GB with BF16 weights) and its kernels wait on memory for it, while the memory link idles
// during the dozen small kernels between two layers' projections. Launched as a node of the step's
// graph that nothing waits for, this runs beside those small kernels.
// Grid (sum over buffers of ceil(units / PF_UNITS)), block 128; `units` are 16-byte units.
#define PF_UNITS 2048u
struct PrefetchArgs {
    const uint4* p[8];
    uint32_t units[8];
    uint32_t n;
};
extern "C" __global__ void smalltide_prefetch(PrefetchArgs a, uint32_t* __restrict__ sink) {
    uint32_t si = a.n, blk0 = 0u;
    #pragma unroll
    for (uint32_t s = 0u; s < 8u; ++s) {
        if (s < a.n && si == a.n) {
            uint32_t nb = (a.units[s] + PF_UNITS - 1u) / PF_UNITS;
            if (blockIdx.x < blk0 + nb) si = s; else blk0 += nb;
        }
    }
    if (si >= a.n) return;
    const uint32_t u0 = (blockIdx.x - blk0) * PF_UNITS;
    const uint32_t n_u = min(PF_UNITS, a.units[si] - u0);
    const uint4* b = a.p[si] + u0;
    uint32_t acc = 0u;
    for (uint32_t i = threadIdx.x; i < n_u; i += 16u * blockDim.x) {
        uint4 v[16];
        #pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) v[j] = (i + j * blockDim.x < n_u) ? b[i + j * blockDim.x] : make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) acc += v[j].x ^ v[j].w;
    }
    // The loads have to feed something the compiler cannot drop.
    if (acc == 0x9E3779B9u) sink[threadIdx.x & 15u] = acc;
}

// Up to 8 rows: the block first copies the rows' activations into shared memory (every warp of the
// kernel above reads all of them from global memory, twice the bytes of the weights it streams),
// then a span costs one weight load, one shared-memory load and two mma.
// The activations arrive BF16 (`seg.x` points at uint16 rows here, rounded once by the caller) and
// are copied with cp.async while the first weights are already on their way. Rounding them in the
// block, a load and a store per iteration, was a memory round trip per iteration before any
// weight was asked for: 45 to 180 of them per launch with the 1 or 2 warps per block the caller
// picks, 8 to 12 us of every launch of a draft-verify step (it has about 190).
// A block of W warps serves 8 W output rows of ONE segment (its activations); blocks are numbered
// segment after segment: ceil(n_rows / (8 W)) each. An SM reads memory at a limited rate (about
// 8.7 GB/s here), so the caller picks W small enough that the grid covers every SM, and the
// shared memory is sized to the rows (m_rows * max k_cols * 2 bytes, dynamic) so several blocks
// fit on one.
// All segments BF16, k_cols a multiple of 32, 1 <= m_rows <= 8.
// Grid (sum over segments of ceil(n_rows / (8 W))), block W * 32, shared m_rows * max_k * 2 bytes.
#define GM_PIPE 8u
__device__ __forceinline__ void st_xstream_mma_pipe(
    const uint4* __restrict__ w, const uint4* __restrict__ xr,
    uint4 wv0[GM_PIPE], uint32_t spans,
    float& c0, float& c1, float& c2, float& c3
) {
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    uint4 wv1[GM_PIPE];
    for (uint32_t s0 = 0u; s0 < spans; s0 += 2u * GM_PIPE) {
        if (s0 + GM_PIPE < spans) {
            #pragma unroll
            for (uint32_t j = 0u; j < GM_PIPE; ++j) {
                uint32_t sp = s0 + GM_PIPE + j;
                wv1[j] = (sp < spans) ? w[sp << 2] : z4;
            }
        }
        #pragma unroll
        for (uint32_t j = 0u; j < GM_PIPE; ++j) {
            uint32_t sp = s0 + j;
            if (sp >= spans) break;
            uint4 xv = xr[sp << 2];
            st_mma_m16n8k16_bf16(c0, c1, c2, c3, xv.x, 0u, xv.y, 0u, wv0[j].x, wv0[j].y, c0, c1, c2, c3);
            st_mma_m16n8k16_bf16(c0, c1, c2, c3, xv.z, 0u, xv.w, 0u, wv0[j].z, wv0[j].w, c0, c1, c2, c3);
        }
        if (s0 + GM_PIPE >= spans) break;
        if (s0 + 2u * GM_PIPE < spans) {
            #pragma unroll
            for (uint32_t j = 0u; j < GM_PIPE; ++j) {
                uint32_t sp = s0 + 2u * GM_PIPE + j;
                wv0[j] = (sp < spans) ? w[sp << 2] : z4;
            }
        }
        #pragma unroll
        for (uint32_t j = 0u; j < GM_PIPE; ++j) {
            uint32_t sp = s0 + GM_PIPE + j;
            if (sp >= spans) break;
            uint4 xv = xr[sp << 2];
            st_mma_m16n8k16_bf16(c0, c1, c2, c3, xv.x, 0u, xv.y, 0u, wv1[j].x, wv1[j].y, c0, c1, c2, c3);
            st_mma_m16n8k16_bf16(c0, c1, c2, c3, xv.z, 0u, xv.w, 0u, wv1[j].z, wv1[j].w, c0, c1, c2, c3);
        }
    }
}

extern "C" __global__ void smalltide_gemv_multi_bf16_xstream(GemvMultiArgs a, uint32_t m_rows) {
    extern __shared__ __align__(16) uint16_t xs[];
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    const uint32_t rows_per_block = blockDim.x >> 2;
    uint32_t si = a.n_seg, blk0 = 0u;
    #pragma unroll
    for (uint32_t s = 0u; s < 8u; ++s) {
        if (s < a.n_seg && si == a.n_seg) {
            uint32_t nb = (a.seg[s].n_rows + rows_per_block - 1u) / rows_per_block;
            if (blockIdx.x < blk0 + nb) si = s; else blk0 += nb;
        }
    }
    if (si >= a.n_seg) return;
    const GemvSeg sg = a.seg[si];
    const uint32_t k_cols = sg.k_cols;
    // activations (BF16 [row][k]) -> shared memory, 16 bytes per copy
    {
        const uint8_t* xsrc = reinterpret_cast<const uint8_t*>(sg.x);
        uint8_t* xdst = reinterpret_cast<uint8_t*>(xs);
        const uint32_t units = (m_rows * k_cols) >> 3;
        for (uint32_t u = tid; u < units; u += blockDim.x) st_cp_async16(xdst + u * 16u, xsrc + u * 16u);
        st_cp_async_commit();
    }
    const uint32_t n0 = (blockIdx.x - blk0) * rows_per_block + warp * 8u;
    const bool active = n0 < sg.n_rows;
    const bool n_ok = n0 + g < sg.n_rows;
    const uint4* w = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(sg.w) + static_cast<size_t>(n_ok ? n0 + g : 0u) * k_cols) + t;
    const bool r_ok = g < m_rows;
    const uint4* xr = reinterpret_cast<const uint4*>(xs + static_cast<size_t>(r_ok ? g : 0u) * k_cols) + t;
    const uint32_t spans = k_cols >> 5;
    // The first weights are asked for before the activations are waited on.
    uint4 wv0[GM_PIPE];
    #pragma unroll
    for (uint32_t j = 0u; j < GM_PIPE; ++j) wv0[j] = (active && j < spans) ? w[j << 2] : make_uint4(0u, 0u, 0u, 0u);
    st_cp_async_wait(0u);
    __syncthreads();
    if (!active) return;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    st_xstream_mma_pipe(w, xr, wv0, spans, c0, c1, c2, c3);
    if (r_ok) {
        const uint32_t n = n0 + 2u * t;
        float* y = sg.y + static_cast<size_t>(g) * sg.n_rows + n;
        if (n < sg.n_rows) y[0] = c0;
        if (n + 1u < sg.n_rows) y[1] = c1;
    }
}

// Cross-block Split-K BF16 streaming GEMV for tiny-N, large-K projections (e.g. loop-controller
// `down` matrices: 3 x 64 = 192 rows, k = 4608, where non-split launches only 24 blocks on 188 SMs).
// Grid (sum_s ceil(n_rows / (8 * W)), sk, 1), block W * 32, shared m_rows * max_sp_per * 64 bytes.
extern "C" __global__ void smalltide_gemv_multi_bf16_xstream_sk(
    GemvMultiArgs a, float* __restrict__ partials, uint32_t m_rows, uint32_t sk
) {
    extern __shared__ __align__(16) uint16_t xs[];
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    const uint32_t rows_per_block = blockDim.x >> 2;
    uint32_t si = a.n_seg, blk0 = 0u;
    #pragma unroll
    for (uint32_t s = 0u; s < 8u; ++s) {
        if (s < a.n_seg && si == a.n_seg) {
            uint32_t nb = (a.seg[s].n_rows + rows_per_block - 1u) / rows_per_block;
            if (blockIdx.x < blk0 + nb) si = s; else blk0 += nb;
        }
    }
    if (si >= a.n_seg) return;
    const GemvSeg sg = a.seg[si];
    const uint32_t k_cols = sg.k_cols, spans = k_cols >> 5;
    const uint32_t split = blockIdx.y;
    const uint32_t sp_per = (spans + sk - 1u) / sk;
    const uint32_t sp_beg = split * sp_per;
    const uint32_t sp_end = min(spans, sp_beg + sp_per);
    const uint32_t sp_cnt = (sp_end > sp_beg) ? (sp_end - sp_beg) : 0u;
    const uint32_t n0 = (blockIdx.x - blk0) * rows_per_block + warp * 8u;
    const bool active = n0 < sg.n_rows;
    const bool r_ok = g < m_rows;
    if (sp_cnt == 0u) {
        if (active && r_ok) {
            const uint32_t n = n0 + 2u * t;
            const uint32_t grow = sg.row_start + n;
            float* dst = partials + (static_cast<size_t>(split) * m_rows + g) * a.total_rows + grow;
            if (n < sg.n_rows) dst[0] = 0.0f;
            if (n + 1u < sg.n_rows) dst[1] = 0.0f;
        }
        return;
    }
    // Copy only this split's K-slice of BF16 activations into shared memory via cp.async.
    const uint32_t units_per_row = sp_cnt * 4u; // 4 x 16B per 32-BF16 span
    {
        const uint8_t* xsrc = reinterpret_cast<const uint8_t*>(sg.x);
        uint8_t* xdst = reinterpret_cast<uint8_t*>(xs);
        const uint32_t row_units = k_cols >> 3;
        const uint32_t tot_units = m_rows * units_per_row;
        for (uint32_t u = tid; u < tot_units; u += blockDim.x) {
            uint32_t row = u / units_per_row;
            uint32_t cu = u - row * units_per_row;
            st_cp_async16(
                xdst + u * 16u,
                xsrc + (static_cast<size_t>(row) * row_units + sp_beg * 4u + cu) * 16u
            );
        }
        st_cp_async_commit();
    }
    const bool n_ok = n0 + g < sg.n_rows;
    const uint4* w = reinterpret_cast<const uint4*>(
        reinterpret_cast<const uint16_t*>(sg.w) + static_cast<size_t>(n_ok ? n0 + g : 0u) * k_cols
    ) + (sp_beg << 2) + t;
    const uint4* xr = reinterpret_cast<const uint4*>(xs + static_cast<size_t>(r_ok ? g : 0u) * (sp_cnt * 32u)) + t;
    uint4 wv0[GM_PIPE];
    #pragma unroll
    for (uint32_t j = 0u; j < GM_PIPE; ++j) wv0[j] = (active && j < sp_cnt) ? w[j << 2] : make_uint4(0u, 0u, 0u, 0u);
    st_cp_async_wait(0u);
    __syncthreads();
    if (!active) return;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    st_xstream_mma_pipe(w, xr, wv0, sp_cnt, c0, c1, c2, c3);
    if (r_ok) {
        const uint32_t n = n0 + 2u * t;
        const uint32_t grow = sg.row_start + n;
        float* dst = partials + (static_cast<size_t>(split) * m_rows + g) * a.total_rows + grow;
        if (n < sg.n_rows) dst[0] = c0;
        if (n + 1u < sg.n_rows) dst[1] = c1;
    }
}

// Deterministic reduction for `smalltide_gemv_multi_bf16_xstream_sk`: sums `sk` K-splits in order
// 0..sk-1 and writes into each segment's `y`. Grid (ceil(m_rows * total_rows / 256)), block 256.
extern "C" __global__ void smalltide_splitk_reduce_f32(
    GemvMultiArgs a, const float* __restrict__ partials, uint32_t m_rows, uint32_t sk
) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = m_rows * a.total_rows;
    if (idx >= total) return;
    const uint32_t row = idx / a.total_rows;
    const uint32_t grow = idx - row * a.total_rows;
    float acc = 0.0f;
    const size_t stride = static_cast<size_t>(total);
    for (uint32_t s = 0u; s < sk; ++s) {
        acc += partials[static_cast<size_t>(s) * stride + idx];
    }
    uint32_t si = 0u;
    #pragma unroll
    for (uint32_t s = 1u; s < 8u; ++s) {
        if (s < a.n_seg && grow >= a.seg[s].row_start) si = s;
    }
    const GemvSeg sg = a.seg[si];
    const uint32_t col = grow - sg.row_start;
    if (col < sg.n_rows) sg.y[static_cast<size_t>(row) * sg.n_rows + col] = acc;
}

// Same as `smalltide_gemv_multi_bf16_xstream`, reading f32 activations directly and rounding to
// BF16 into shared memory WHILE the first cold DRAM weight loads are already in flight (saves the
// separate `f32_to_bf16_multi` launch + global BF16 write/read round-trip on every projection).
extern "C" __global__ void smalltide_gemv_multi_bf16_xstream_f32(GemvMultiArgs a, uint32_t m_rows) {
    extern __shared__ __align__(16) uint16_t xs[];
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    const uint32_t rows_per_block = blockDim.x >> 2;
    uint32_t si = a.n_seg, blk0 = 0u;
    #pragma unroll
    for (uint32_t s = 0u; s < 8u; ++s) {
        if (s < a.n_seg && si == a.n_seg) {
            uint32_t nb = (a.seg[s].n_rows + rows_per_block - 1u) / rows_per_block;
            if (blockIdx.x < blk0 + nb) si = s; else blk0 += nb;
        }
    }
    if (si >= a.n_seg) return;
    const GemvSeg sg = a.seg[si];
    const uint32_t k_cols = sg.k_cols;
    const uint32_t n0 = (blockIdx.x - blk0) * rows_per_block + warp * 8u;
    const bool active = n0 < sg.n_rows;
    const bool n_ok = n0 + g < sg.n_rows;
    const uint4* w = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(sg.w) + static_cast<size_t>(n_ok ? n0 + g : 0u) * k_cols) + t;
    const uint32_t spans = k_cols >> 5;
    // Issue cold DRAM weight loads FIRST so the L2 f32->bf16 activation load+round overlaps them.
    uint4 wv0[GM_PIPE];
    #pragma unroll
    for (uint32_t j = 0u; j < GM_PIPE; ++j) wv0[j] = (active && j < spans) ? w[j << 2] : make_uint4(0u, 0u, 0u, 0u);
    {
        const float4* xsrc = reinterpret_cast<const float4*>(sg.x);
        uint2* xdst = reinterpret_cast<uint2*>(xs);
        const uint32_t nq = (m_rows * k_cols) >> 2;
        const uint32_t step = blockDim.x * 4u;
        for (uint32_t u0 = tid; u0 < nq; u0 += step) {
            float4 fv[4];
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                uint32_t u = u0 + j * blockDim.x;
                fv[j] = (u < nq) ? xsrc[u] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                uint32_t u = u0 + j * blockDim.x;
                if (u < nq) {
                    xdst[u] = make_uint2(pack_bf16x2_rne(fv[j].x, fv[j].y), pack_bf16x2_rne(fv[j].z, fv[j].w));
                }
            }
        }
    }
    __syncthreads();
    if (!active) return;
    const bool r_ok = g < m_rows;
    const uint4* xr = reinterpret_cast<const uint4*>(xs + static_cast<size_t>(r_ok ? g : 0u) * k_cols) + t;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    st_xstream_mma_pipe(w, xr, wv0, spans, c0, c1, c2, c3);
    if (r_ok) {
        const uint32_t n = n0 + 2u * t;
        float* y = sg.y + static_cast<size_t>(g) * sg.n_rows + n;
        if (n < sg.n_rows) y[0] = c0;
        if (n + 1u < sg.n_rows) y[1] = c1;
    }
}

// `smalltide_gemm_f32_rows` for at most 8 rows (router, sinks and tap projections of a decode /
// verify pass, and of a small prefill chunk): the same sums in the same order per lane, with
// cp.async activation staging overlapped by the first weight loads and double-buffered weight
// pipelining (GF_PIPE = 8).
// Grid (ceil(n_rows / (blockDim / 32))), block a multiple of 32, shared m_rows * k_cols * 4 bytes.
#define GF_PIPE 8u
__device__ __forceinline__ void st_gemm_f32_few_body(
    float* __restrict__ y, const float* __restrict__ xs, const float4* __restrict__ wv,
    float4 a0[GF_PIPE], uint32_t bm, uint32_t n_rows, uint32_t k_cols, uint32_t n, uint32_t lane
) {
    const uint32_t nq = k_cols >> 2;
    const float4 zf = make_float4(0, 0, 0, 0);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float4 a1[GF_PIPE];
    for (uint32_t i0 = lane; i0 < nq; i0 += 2u * GF_PIPE * 32u) {
        const uint32_t i1 = i0 + GF_PIPE * 32u;
        if (i1 < nq) {
            #pragma unroll
            for (uint32_t j = 0u; j < GF_PIPE; ++j) a1[j] = (i1 + 32u * j < nq) ? wv[i1 + 32u * j] : zf;
        }
        #pragma unroll
        for (uint32_t j = 0u; j < GF_PIPE; ++j) {
            uint32_t i = i0 + 32u * j;
            if (i < nq) {
                #pragma unroll
                for (uint32_t r = 0; r < 8u; ++r) {
                    if (r < bm) {
                        float4 b = reinterpret_cast<const float4*>(xs + static_cast<size_t>(r) * k_cols)[i];
                        acc[r] = fmaf(a0[j].x, b.x, fmaf(a0[j].y, b.y, fmaf(a0[j].z, b.z, fmaf(a0[j].w, b.w, acc[r]))));
                    }
                }
            }
        }
        if (i1 >= nq) break;
        const uint32_t i2 = i0 + 2u * GF_PIPE * 32u;
        if (i2 < nq) {
            #pragma unroll
            for (uint32_t j = 0u; j < GF_PIPE; ++j) a0[j] = (i2 + 32u * j < nq) ? wv[i2 + 32u * j] : zf;
        }
        #pragma unroll
        for (uint32_t j = 0u; j < GF_PIPE; ++j) {
            uint32_t i = i1 + 32u * j;
            if (i < nq) {
                #pragma unroll
                for (uint32_t r = 0; r < 8u; ++r) {
                    if (r < bm) {
                        float4 b = reinterpret_cast<const float4*>(xs + static_cast<size_t>(r) * k_cols)[i];
                        acc[r] = fmaf(a1[j].x, b.x, fmaf(a1[j].y, b.y, fmaf(a1[j].z, b.z, fmaf(a1[j].w, b.w, acc[r]))));
                    }
                }
            }
        }
    }
    #pragma unroll
    for (uint32_t r = 0; r < 8u; ++r) {
        if (r < bm) {
            float s = wave32_sum(acc[r]);
            if (lane == 0u) y[static_cast<size_t>(r) * n_rows + n] = s;
        }
    }
}

// Tiled `K_TILE = 1024` (= GF_PIPE * 32 float4s) F32 GEMM for `m_rows <= 8`:
// caps dynamic shared memory at `<= 32 KB` (`bm * min(k_cols, 1024) * 4`), eliminating both
// Blackwell's >48 KB SMEM carveout flush AND the slow `rows = 7, 8` LDG fallback!
// Grid (ceil(n_rows / (blockDim / 32))), block a multiple of 32, shared `bm * min(k_cols, 1024) * 4`.
extern "C" __global__ void smalltide_gemm_f32_rows_few(
    float* __restrict__ y, const float* __restrict__ x, const float* __restrict__ w,
    uint32_t m_rows, uint32_t n_rows, uint32_t k_cols
) {
    extern __shared__ __align__(16) float xs_f[];
    const uint32_t bm = min(8u, m_rows);
    const uint32_t n = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    const bool active = n < n_rows;
    const float4* wv = reinterpret_cast<const float4*>(w + static_cast<size_t>(active ? n : 0u) * k_cols);
    const uint32_t k_tile = min(1024u, k_cols);
    const float4 zf = make_float4(0, 0, 0, 0);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (uint32_t k0 = 0u; k0 < k_cols; k0 += 1024u) {
        const uint32_t tk = min(1024u, k_cols - k0);
        const uint32_t tq = tk >> 2;
        const uint32_t units = bm * tq;
        {
            uint8_t* xdst = reinterpret_cast<uint8_t*>(xs_f);
            for (uint32_t u = threadIdx.x; u < units; u += blockDim.x) {
                uint32_t r = u / tq;
                uint32_t q = u - r * tq;
                const uint8_t* xsrc = reinterpret_cast<const uint8_t*>(x + static_cast<size_t>(r) * k_cols + k0 + (q << 2));
                st_cp_async16(xdst + u * 16u, xsrc);
            }
            st_cp_async_commit();
        }
        const uint32_t q0 = k0 >> 2;
        float4 a0[GF_PIPE];
        #pragma unroll
        for (uint32_t j = 0u; j < GF_PIPE; ++j) {
            a0[j] = (active && lane + 32u * j < tq) ? __ldg(wv + q0 + lane + 32u * j) : zf;
        }
        st_cp_async_wait(0u);
        __syncthreads();
        if (active) {
            #pragma unroll
            for (uint32_t j = 0u; j < GF_PIPE; ++j) {
                uint32_t qi = lane + 32u * j;
                if (qi < tq) {
                    #pragma unroll
                    for (uint32_t r = 0u; r < 8u; ++r) {
                        if (r < bm) {
                            float4 b = reinterpret_cast<const float4*>(xs_f + static_cast<size_t>(r) * tk)[qi];
                            acc[r] = fmaf(a0[j].x, b.x, fmaf(a0[j].y, b.y, fmaf(a0[j].z, b.z, fmaf(a0[j].w, b.w, acc[r]))));
                        }
                    }
                }
            }
        }
        if (k0 + 1024u < k_cols) __syncthreads();
    }
    if (!active) return;
    #pragma unroll
    for (uint32_t r = 0u; r < 8u; ++r) {
        if (r < bm) {
            float s = wave32_sum(acc[r]);
            if (lane == 0u) y[static_cast<size_t>(r) * n_rows + n] = s;
        }
    }
}

// Zero-shared-memory L2-cached variant of `smalltide_gemm_f32_rows_few` for `m_rows <= 8`:
// removes the 96 KB shared-memory cap (fixing `rows = 7, 8` fallback to slow `gemm_f32_rows` on
// K=4096 routers!) and allows 1 warp/block (288 blocks -> full 188-SM saturation on Blackwell).
extern "C" __global__ void smalltide_gemm_f32_rows_few_ldg(
    float* __restrict__ y, const float* __restrict__ x, const float* __restrict__ w,
    uint32_t m_rows, uint32_t n_rows, uint32_t k_cols
) {
    const uint32_t bm = min(8u, m_rows);
    const uint32_t n = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (n >= n_rows) return;
    const uint32_t lane = threadIdx.x & 31u;
    const float4* wv = reinterpret_cast<const float4*>(w + static_cast<size_t>(n) * k_cols);
    const uint32_t nq = k_cols >> 2;
    const float4 zf = make_float4(0, 0, 0, 0);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float4 a0[GF_PIPE], a1[GF_PIPE];
    #pragma unroll
    for (uint32_t j = 0u; j < GF_PIPE; ++j) {
        a0[j] = (lane + 32u * j < nq) ? __ldg(wv + lane + 32u * j) : zf;
    }
    for (uint32_t i0 = lane; i0 < nq; i0 += 2u * GF_PIPE * 32u) {
        const uint32_t i1 = i0 + GF_PIPE * 32u;
        if (i1 < nq) {
            #pragma unroll
            for (uint32_t j = 0u; j < GF_PIPE; ++j) a1[j] = (i1 + 32u * j < nq) ? __ldg(wv + i1 + 32u * j) : zf;
        }
        #pragma unroll
        for (uint32_t j = 0u; j < GF_PIPE; ++j) {
            uint32_t i = i0 + 32u * j;
            if (i < nq) {
                #pragma unroll
                for (uint32_t r = 0u; r < 8u; ++r) {
                    if (r < bm) {
                        float4 b = __ldg(reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * k_cols) + i);
                        acc[r] = fmaf(a0[j].x, b.x, fmaf(a0[j].y, b.y, fmaf(a0[j].z, b.z, fmaf(a0[j].w, b.w, acc[r]))));
                    }
                }
            }
        }
        if (i1 >= nq) break;
        const uint32_t i2 = i0 + 2u * GF_PIPE * 32u;
        if (i2 < nq) {
            #pragma unroll
            for (uint32_t j = 0u; j < GF_PIPE; ++j) a0[j] = (i2 + 32u * j < nq) ? __ldg(wv + i2 + 32u * j) : zf;
        }
        #pragma unroll
        for (uint32_t j = 0u; j < GF_PIPE; ++j) {
            uint32_t i = i1 + 32u * j;
            if (i < nq) {
                #pragma unroll
                for (uint32_t r = 0u; r < 8u; ++r) {
                    if (r < bm) {
                        float4 b = __ldg(reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * k_cols) + i);
                        acc[r] = fmaf(a1[j].x, b.x, fmaf(a1[j].y, b.y, fmaf(a1[j].z, b.z, fmaf(a1[j].w, b.w, acc[r]))));
                    }
                }
            }
        }
    }
    #pragma unroll
    for (uint32_t r = 0u; r < 8u; ++r) {
        if (r < bm) {
            float s = wave32_sum(acc[r]);
            if (lane == 0u) y[static_cast<size_t>(r) * n_rows + n] = s;
        }
    }
}

// Zero-SMEM double-buffered __ldg multi-segment F32 GEMV for up to 8 rows (`1 <= m_rows <= 8`, any `k_cols % 4 == 0`).
// Fuses `in_proj_a + in_proj_b` (30 launches/step) and `shared_expert_gate + router_w` (40 launches/step)
// with ZERO shared memory, ZERO barriers, and ZERO >48 KB carveout flush!
// Grid (sum over segments of ceil(n_rows / (blockDim / 32))), block W * 32.
extern "C" __global__ void smalltide_gemv_multi_f32_few(GemvMultiArgs a, uint32_t m_rows) {
    const uint32_t rows_per_block = blockDim.x >> 5;
    uint32_t si = a.n_seg, blk0 = 0u;
    #pragma unroll
    for (uint32_t s = 0u; s < 8u; ++s) {
        if (s < a.n_seg && si == a.n_seg) {
            uint32_t nb = (a.seg[s].n_rows + rows_per_block - 1u) / rows_per_block;
            if (blockIdx.x < blk0 + nb) si = s; else blk0 += nb;
        }
    }
    if (si >= a.n_seg) return;
    const GemvSeg sg = a.seg[si];
    const uint32_t n = (blockIdx.x - blk0) * rows_per_block + (threadIdx.x >> 5);
    if (n >= sg.n_rows) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t bm = min(8u, m_rows);
    const float4* wv = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(sg.w) + static_cast<size_t>(n) * sg.k_cols);
    const uint32_t nq = sg.k_cols >> 2;
    const float4 zf = make_float4(0, 0, 0, 0);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float4 a0[GF_PIPE], a1[GF_PIPE];
    #pragma unroll
    for (uint32_t j = 0u; j < GF_PIPE; ++j) {
        a0[j] = (lane + 32u * j < nq) ? __ldg(wv + lane + 32u * j) : zf;
    }
    for (uint32_t i0 = lane; i0 < nq; i0 += 2u * GF_PIPE * 32u) {
        const uint32_t i1 = i0 + GF_PIPE * 32u;
        if (i1 < nq) {
            #pragma unroll
            for (uint32_t j = 0u; j < GF_PIPE; ++j) a1[j] = (i1 + 32u * j < nq) ? __ldg(wv + i1 + 32u * j) : zf;
        }
        #pragma unroll
        for (uint32_t j = 0u; j < GF_PIPE; ++j) {
            uint32_t i = i0 + 32u * j;
            if (i < nq) {
                #pragma unroll
                for (uint32_t r = 0u; r < 8u; ++r) {
                    if (r < bm) {
                        float4 b = __ldg(reinterpret_cast<const float4*>(sg.x + static_cast<size_t>(r) * sg.k_cols) + i);
                        acc[r] = fmaf(a0[j].x, b.x, fmaf(a0[j].y, b.y, fmaf(a0[j].z, b.z, fmaf(a0[j].w, b.w, acc[r]))));
                    }
                }
            }
        }
        if (i1 >= nq) break;
        const uint32_t i2 = i0 + 2u * GF_PIPE * 32u;
        if (i2 < nq) {
            #pragma unroll
            for (uint32_t j = 0u; j < GF_PIPE; ++j) a0[j] = (i2 + 32u * j < nq) ? __ldg(wv + i2 + 32u * j) : zf;
        }
        #pragma unroll
        for (uint32_t j = 0u; j < GF_PIPE; ++j) {
            uint32_t i = i1 + 32u * j;
            if (i < nq) {
                #pragma unroll
                for (uint32_t r = 0u; r < 8u; ++r) {
                    if (r < bm) {
                        float4 b = __ldg(reinterpret_cast<const float4*>(sg.x + static_cast<size_t>(r) * sg.k_cols) + i);
                        acc[r] = fmaf(a1[j].x, b.x, fmaf(a1[j].y, b.y, fmaf(a1[j].z, b.z, fmaf(a1[j].w, b.w, acc[r]))));
                    }
                }
            }
        }
    }
    #pragma unroll
    for (uint32_t r = 0u; r < 8u; ++r) {
        if (r < bm) {
            float s = wave32_sum(acc[r]);
            if (lane == 0u) sg.y[static_cast<size_t>(r) * sg.n_rows + n] = s;
        }
    }
}

// Split-K warp-cooperative multi-segment F32 GEMV for small output counts (`total_rows <= 512`, `1 <= m_rows <= 8`).
// Each CTA owns 1 output row with `kw = blockDim.x / 32` (2..8) warps collaborating across K,
// saturating wide GPUs (e.g. 170-188 SMs) on tiny control matrices (`w_decay+w_beta`, `router_gate`).
// Grid: (total_rows, 1, 1), Block: kw * 32.
extern "C" __global__ void smalltide_gemv_multi_f32_few_kw(GemvMultiArgs a, uint32_t m_rows) {
    const uint32_t n0 = blockIdx.x;
    if (n0 >= a.total_rows) return;
    uint32_t si = 0u;
    #pragma unroll
    for (uint32_t s = 1u; s < 8u; ++s) {
        if (s < a.n_seg && n0 >= a.seg[s].row_start) si = s;
    }
    const GemvSeg sg = a.seg[si];
    const uint32_t n = n0 - sg.row_start;
    if (n >= sg.n_rows) return;

    const uint32_t kw = blockDim.x >> 5;
    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t bm = min(8u, m_rows);
    const float4* wv = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(sg.w) + static_cast<size_t>(n) * sg.k_cols);
    const uint32_t nq = sg.k_cols >> 2;
    const uint32_t stride = kw * 32u;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint32_t i = wid * 32u + lane;
    if (i < nq) {
        float4 w_cur = __ldg(wv + i);
        st_pdl_wait();
        for (; i < nq; i += stride) {
            uint32_t i_next = i + stride;
            float4 w_nxt = (i_next < nq) ? __ldg(wv + i_next) : make_float4(0, 0, 0, 0);
            #pragma unroll
            for (uint32_t r = 0u; r < 8u; ++r) {
                if (r < bm) {
                    float4 b = st_ld_pdl_f4(reinterpret_cast<const float4*>(sg.x + static_cast<size_t>(r) * sg.k_cols) + i);
                    acc[r] = fmaf(w_cur.x, b.x, fmaf(w_cur.y, b.y, fmaf(w_cur.z, b.z, fmaf(w_cur.w, b.w, acc[r]))));
                }
            }
            w_cur = w_nxt;
        }
    }

    __shared__ float s_red[8][8];
    #pragma unroll
    for (uint32_t r = 0u; r < 8u; ++r) {
        if (r < bm) {
            float s = wave32_sum(acc[r]);
            if (lane == 0u) s_red[wid][r] = s;
        }
    }
    __syncthreads();
    if (wid == 0u && lane < bm) {
        float tot = 0.0f;
        for (uint32_t w = 0u; w < kw; ++w) tot += s_red[w][lane];
        sg.y[static_cast<size_t>(lane) * sg.n_rows + n] = tot;
    }
}

// Single-pass `9 <= m_rows <= 16` split-K warp-cooperative multi-segment F32 GEMV.
// Halves F32 weight traffic and launch count vs 2x r8 passes (`REG:80 STACK:0 LOCAL:0`).
// Grid: (total_rows, 1, 1), Block: kw * 32 (kw in 2..8).
extern "C" __global__ void smalltide_gemv_multi_f32_few_kw_r16(GemvMultiArgs a, uint32_t m_rows) {
    const uint32_t n0 = blockIdx.x;
    if (n0 >= a.total_rows) return;
    uint32_t si = 0u;
    #pragma unroll
    for (uint32_t s = 1u; s < 8u; ++s) {
        if (s < a.n_seg && n0 >= a.seg[s].row_start) si = s;
    }
    const GemvSeg sg = a.seg[si];
    const uint32_t n = n0 - sg.row_start;
    if (n >= sg.n_rows) return;

    const uint32_t kw = blockDim.x >> 5;
    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t bm = min(16u, m_rows);
    const float4* wv = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(sg.w) + static_cast<size_t>(n) * sg.k_cols);
    const uint32_t nq = sg.k_cols >> 2;
    const uint32_t stride = kw * 32u;

    float acc[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    uint32_t i = wid * 32u + lane;
    if (i < nq) {
        float4 w_cur = __ldg(wv + i);
        st_pdl_wait();
        for (; i < nq; i += stride) {
            uint32_t i_next = i + stride;
            float4 w_nxt = (i_next < nq) ? __ldg(wv + i_next) : make_float4(0, 0, 0, 0);
            #pragma unroll
            for (uint32_t r = 0u; r < 16u; ++r) {
                if (r < bm) {
                    float4 b = st_ld_pdl_f4(reinterpret_cast<const float4*>(sg.x + static_cast<size_t>(r) * sg.k_cols) + i);
                    acc[r] = fmaf(w_cur.x, b.x, fmaf(w_cur.y, b.y, fmaf(w_cur.z, b.z, fmaf(w_cur.w, b.w, acc[r]))));
                }
            }
            w_cur = w_nxt;
        }
    }

    __shared__ float s_red[8][16];
    #pragma unroll
    for (uint32_t r = 0u; r < 16u; ++r) {
        if (r < bm) {
            float s = wave32_sum(acc[r]);
            if (lane == 0u) s_red[wid][r] = s;
        }
    }
    __syncthreads();
    if (wid == 0u && lane < bm) {
        float tot = 0.0f;
        for (uint32_t w = 0u; w < kw; ++w) tot += s_red[w][lane];
        sg.y[static_cast<size_t>(lane) * sg.n_rows + n] = tot;
    }
}

// 9 to 64 rows (several streams decoding together, small prefill chunks): the weights are still
// what has to be read once, so each warp streams 8 weight rows directly as above, but the rows'
// activations no longer fit in shared memory whole. They arrive BF16 in global memory (`seg.x`
// points at uint16 rows here, rounded by the caller) and the block copies GH_SPANS 32-input spans
// of all rows (512 bytes each) per stage into a two-stage ring with cp.async, a stage ahead; a
// stage per span would be a barrier and a round trip per span (measured: 14 ms of a 40 ms
// 8-stream verify step).
// Same mma slots as the kernels above, so a row gets the same sums in every one of them.
// A block of W warps serves 8 W output rows of ONE segment; blocks are numbered segment after
// segment. All segments BF16, k_cols a multiple of 32, 1 <= m_rows <= 64.
// Grid (sum over segments of ceil(n_rows / (8 W))), block W * 32, shared 2 * m_rows * 512 bytes.
#define GH_SPANS 8u
extern "C" __global__ void smalltide_gemv_multi_bf16_hstream(GemvMultiArgs a, uint32_t m_rows) {
    extern __shared__ __align__(16) uint8_t xs_h[];
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    const uint32_t rows_per_block = blockDim.x >> 2;
    uint32_t si = a.n_seg, blk0 = 0u;
    #pragma unroll
    for (uint32_t s = 0u; s < 8u; ++s) {
        if (s < a.n_seg && si == a.n_seg) {
            uint32_t nb = (a.seg[s].n_rows + rows_per_block - 1u) / rows_per_block;
            if (blockIdx.x < blk0 + nb) si = s; else blk0 += nb;
        }
    }
    if (si >= a.n_seg) return;
    const GemvSeg sg = a.seg[si];
    const uint32_t k_cols = sg.k_cols, spans = k_cols >> 5;
    const uint32_t n_stages = (spans + GH_SPANS - 1u) / GH_SPANS;
    const uint8_t* xb = reinterpret_cast<const uint8_t*>(sg.x);
    const size_t x_row = static_cast<size_t>(k_cols) * 2u;
    const uint32_t stage_bytes = m_rows * (GH_SPANS * 64u);
    const uint32_t n_groups = (m_rows + 15u) >> 4;
    const uint32_t n0 = (blockIdx.x - blk0) * rows_per_block + warp * 8u;
    const bool active = n0 < sg.n_rows;
    const bool n_ok = n0 + g < sg.n_rows;
    const uint4* w = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(sg.w) + static_cast<size_t>(n_ok ? n0 + g : 0u) * k_cols) + t;

    // Stage q: spans 8 q .. 8 q + 7 of every row, 16 bytes per copy (32 per row and stage).
    auto stage = [&](uint32_t q) {
        uint8_t* dst = xs_h + (q & 1u) * stage_bytes;
        const uint32_t units = min(GH_SPANS, spans - q * GH_SPANS) * 4u; // per row
        for (uint32_t u = tid; u < m_rows * (GH_SPANS * 4u); u += blockDim.x) {
            uint32_t row = u / (GH_SPANS * 4u), part = u % (GH_SPANS * 4u);
            if (part < units) st_cp_async16(dst + row * (GH_SPANS * 64u) + part * 16u, xb + row * x_row + (q * GH_SPANS) * 64u + part * 16u);
        }
        st_cp_async_commit();
    };
    float c[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) { c[r][0] = 0.0f; c[r][1] = 0.0f; c[r][2] = 0.0f; c[r][3] = 0.0f; }
    stage(0u);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    uint4 wv[GH_SPANS];
    if (active) {
        #pragma unroll
        for (uint32_t j = 0u; j < GH_SPANS; ++j) wv[j] = (j < spans) ? w[j << 2] : z4;
    }
    for (uint32_t q = 0u; q < n_stages; ++q) {
        st_cp_async_wait(0u);
        __syncthreads(); // stage q is in; every warp is done with the other buffer
        if (q + 1u < n_stages) stage(q + 1u);
        if (!active) continue;
        const uint8_t* xq = xs_h + (q & 1u) * stage_bytes;
        const uint32_t sp0 = q * GH_SPANS;
        uint4 wv_nxt[GH_SPANS];
        if (q + 1u < n_stages) {
            const uint32_t sp_nxt = (q + 1u) * GH_SPANS;
            #pragma unroll
            for (uint32_t j = 0u; j < GH_SPANS; ++j) wv_nxt[j] = (sp_nxt + j < spans) ? w[(sp_nxt + j) << 2] : z4;
        }
        #pragma unroll
        for (uint32_t j = 0u; j < GH_SPANS; ++j) {
            if (sp0 + j >= spans) break;
            const uint32_t so = j * 64u;
            #pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                if (r < n_groups) {
                    const uint32_t r_lo = 16u * r + g, r_hi = min(r_lo + 8u, m_rows - 1u);
                    uint4 lo = reinterpret_cast<const uint4*>(xq + min(r_lo, m_rows - 1u) * (GH_SPANS * 64u) + so)[t];
                    uint4 hi = reinterpret_cast<const uint4*>(xq + r_hi * (GH_SPANS * 64u) + so)[t];
                    st_mma_m16n8k16_bf16(c[r][0], c[r][1], c[r][2], c[r][3], lo.x, hi.x, lo.y, hi.y, wv[j].x, wv[j].y, c[r][0], c[r][1], c[r][2], c[r][3]);
                    st_mma_m16n8k16_bf16(c[r][0], c[r][1], c[r][2], c[r][3], lo.z, hi.z, lo.w, hi.w, wv[j].z, wv[j].w, c[r][0], c[r][1], c[r][2], c[r][3]);
                }
            }
        }
        if (q + 1u < n_stages) {
            #pragma unroll
            for (uint32_t j = 0u; j < GH_SPANS; ++j) wv[j] = wv_nxt[j];
        }
    }
    if (!active) return;
    const uint32_t n = n0 + 2u * t;
    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        const uint32_t row_lo = 16u * r + g, row_hi = row_lo + 8u;
        if (row_lo < m_rows) {
            float* y = sg.y + static_cast<size_t>(row_lo) * sg.n_rows + n;
            if (n < sg.n_rows) y[0] = c[r][0];
            if (n + 1u < sg.n_rows) y[1] = c[r][1];
        }
        if (row_hi < m_rows) {
            float* y = sg.y + static_cast<size_t>(row_hi) * sg.n_rows + n;
            if (n < sg.n_rows) y[0] = c[r][2];
            if (n + 1u < sg.n_rows) y[1] = c[r][3];
        }
    }
}

// Cross-block Split-K variant of `smalltide_gemv_multi_bf16_hstream` for tiny-N, large-K
// projections at 9..64 rows (e.g. loop-controller `down`: 192 x 4608, launching 192 blocks
// across all 188 SMs instead of 24). Feeds `smalltide_splitk_reduce_f32`.
// Grid (sum_s ceil(n_rows / (8 * W)), sk, 1), block W * 32, shared 2 * m_rows * 512 bytes.
extern "C" __global__ void smalltide_gemv_multi_bf16_hstream_sk(
    GemvMultiArgs a, float* __restrict__ partials, uint32_t m_rows, uint32_t sk
) {
    extern __shared__ __align__(16) uint8_t xs_h[];
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    const uint32_t rows_per_block = blockDim.x >> 2;
    uint32_t si = a.n_seg, blk0 = 0u;
    #pragma unroll
    for (uint32_t s = 0u; s < 8u; ++s) {
        if (s < a.n_seg && si == a.n_seg) {
            uint32_t nb = (a.seg[s].n_rows + rows_per_block - 1u) / rows_per_block;
            if (blockIdx.x < blk0 + nb) si = s; else blk0 += nb;
        }
    }
    if (si >= a.n_seg) return;
    const GemvSeg sg = a.seg[si];
    const uint32_t k_cols = sg.k_cols, spans = k_cols >> 5;
    const uint32_t split = blockIdx.y;
    const uint32_t sp_per = (spans + sk - 1u) / sk;
    const uint32_t sp_beg = split * sp_per;
    const uint32_t sp_end = min(spans, sp_beg + sp_per);
    const uint32_t sp_cnt = (sp_end > sp_beg) ? (sp_end - sp_beg) : 0u;
    const uint32_t n0 = (blockIdx.x - blk0) * rows_per_block + warp * 8u;
    const bool active = n0 < sg.n_rows;
    const uint32_t n_groups = (m_rows + 15u) >> 4;
    float c[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) { c[r][0] = 0.0f; c[r][1] = 0.0f; c[r][2] = 0.0f; c[r][3] = 0.0f; }
    if (sp_cnt > 0u) {
        const uint32_t n_stages = (sp_cnt + GH_SPANS - 1u) / GH_SPANS;
        const uint8_t* xb = reinterpret_cast<const uint8_t*>(sg.x);
        const size_t x_row = static_cast<size_t>(k_cols) * 2u;
        const uint32_t stage_bytes = m_rows * (GH_SPANS * 64u);
        const bool n_ok = n0 + g < sg.n_rows;
        const uint4* w = reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint16_t*>(sg.w) + static_cast<size_t>(n_ok ? n0 + g : 0u) * k_cols
        ) + (sp_beg << 2) + t;
        auto stage = [&](uint32_t q) {
            uint8_t* dst = xs_h + (q & 1u) * stage_bytes;
            const uint32_t units = min(GH_SPANS, sp_cnt - q * GH_SPANS) * 4u;
            for (uint32_t u = tid; u < m_rows * (GH_SPANS * 4u); u += blockDim.x) {
                uint32_t row = u / (GH_SPANS * 4u), part = u % (GH_SPANS * 4u);
                if (part < units) {
                    st_cp_async16(
                        dst + row * (GH_SPANS * 64u) + part * 16u,
                        xb + row * x_row + (sp_beg + q * GH_SPANS) * 64u + part * 16u
                    );
                }
            }
            st_cp_async_commit();
        };
        stage(0u);
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        uint4 wv[GH_SPANS];
        if (active) {
            #pragma unroll
            for (uint32_t j = 0u; j < GH_SPANS; ++j) wv[j] = (j < sp_cnt) ? w[j << 2] : z4;
        }
        for (uint32_t q = 0u; q < n_stages; ++q) {
            st_cp_async_wait(0u);
            __syncthreads();
            if (q + 1u < n_stages) stage(q + 1u);
            if (!active) continue;
            const uint8_t* xq = xs_h + (q & 1u) * stage_bytes;
            const uint32_t sp0 = q * GH_SPANS;
            uint4 wv_nxt[GH_SPANS];
            if (q + 1u < n_stages) {
                const uint32_t sp_nxt = (q + 1u) * GH_SPANS;
                #pragma unroll
                for (uint32_t j = 0u; j < GH_SPANS; ++j) wv_nxt[j] = (sp_nxt + j < sp_cnt) ? w[(sp_nxt + j) << 2] : z4;
            }
            #pragma unroll
            for (uint32_t j = 0u; j < GH_SPANS; ++j) {
                if (sp0 + j >= sp_cnt) break;
                const uint32_t so = j * 64u;
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    if (r < n_groups) {
                        const uint32_t r_lo = 16u * r + g, r_hi = min(r_lo + 8u, m_rows - 1u);
                        uint4 lo = reinterpret_cast<const uint4*>(xq + min(r_lo, m_rows - 1u) * (GH_SPANS * 64u) + so)[t];
                        uint4 hi = reinterpret_cast<const uint4*>(xq + r_hi * (GH_SPANS * 64u) + so)[t];
                        st_mma_m16n8k16_bf16(c[r][0], c[r][1], c[r][2], c[r][3], lo.x, hi.x, lo.y, hi.y, wv[j].x, wv[j].y, c[r][0], c[r][1], c[r][2], c[r][3]);
                        st_mma_m16n8k16_bf16(c[r][0], c[r][1], c[r][2], c[r][3], lo.z, hi.z, lo.w, hi.w, wv[j].z, wv[j].w, c[r][0], c[r][1], c[r][2], c[r][3]);
                    }
                }
            }
            if (q + 1u < n_stages) {
                #pragma unroll
                for (uint32_t j = 0u; j < GH_SPANS; ++j) wv[j] = wv_nxt[j];
            }
        }
    }
    if (!active) return;
    const uint32_t n = n0 + 2u * t;
    const uint32_t grow = sg.row_start + n;
    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        const uint32_t row_lo = 16u * r + g, row_hi = row_lo + 8u;
        if (row_lo < m_rows) {
            float* dst = partials + (static_cast<size_t>(split) * m_rows + row_lo) * a.total_rows + grow;
            if (n < sg.n_rows) dst[0] = c[r][0];
            if (n + 1u < sg.n_rows) dst[1] = c[r][1];
        }
        if (row_hi < m_rows) {
            float* dst = partials + (static_cast<size_t>(split) * m_rows + row_hi) * a.total_rows + grow;
            if (n < sg.n_rows) dst[0] = c[r][2];
            if (n + 1u < sg.n_rows) dst[1] = c[r][3];
        }
    }
}

// `smalltide_gemm_f32_rows` for many rows (chunked prefill: sinks, tap projections, router): the
// same sums in the same order per lane, but a warp computes 4 output rows for its 8 token rows
// instead of 1, so the token rows are read once per 4 outputs. These matrices have few outputs
// and the kernel was bound by re-reading the activations (54 passes over a 4096-row chunk per
// layer for 216 outputs: 2 GB).
// Grid (ceil(n_rows / 16), ceil(m_rows / 8)), block 128.
extern "C" __global__ void smalltide_gemm_f32_rows_wide(
    float* __restrict__ y, const float* __restrict__ x, const float* __restrict__ w,
    uint32_t m_rows, uint32_t n_rows, uint32_t k_cols
) {
    uint32_t wid = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    uint32_t n0 = (blockIdx.x * 4u + wid) * 4u;
    uint32_t b0 = blockIdx.y * 8u;
    if (n0 >= n_rows || b0 >= m_rows) return;
    uint32_t bm = min(8u, m_rows - b0);
    const float4* wv[4];
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) wv[j] = reinterpret_cast<const float4*>(w + static_cast<size_t>(min(n0 + j, n_rows - 1u)) * k_cols);
    float acc[4][8];
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) acc[j][r] = 0.0f;
    }
    for (uint32_t i = lane; i < (k_cols >> 2); i += 32u) {
        float4 a[4];
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) a[j] = wv[j][i];
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            if (r < bm) {
                float4 b = reinterpret_cast<const float4*>(x + static_cast<size_t>(b0 + r) * k_cols)[i];
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    acc[j][r] = fmaf(a[j].x, b.x, fmaf(a[j].y, b.y, fmaf(a[j].z, b.z, fmaf(a[j].w, b.w, acc[j][r]))));
                }
            }
        }
    }
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        if (n0 + j < n_rows) {
            #pragma unroll
            for (uint32_t r = 0u; r < 8u; ++r) {
                if (r < bm) {
                    float s = wave32_sum(acc[j][r]);
                    if (lane == 0u) y[static_cast<size_t>(b0 + r) * n_rows + n0 + j] = s;
                }
            }
        }
    }
}

// =================================================================================================
// Fused `silu(g) * u` + FP8 xstream GEMM for `shared_down_proj` (`1 <= m_rows <= 8`, `k_cols % 64 == 0`).
// Eliminates all 40 standalone `silu_mul` launches + DRAM round-trips per step!
// =================================================================================================
#define FP8_X_KCHUNK 512u
#define FP8_KW_PIPE 2u

__device__ __forceinline__ void st_fp8_mma_4x(
    float& d0, float& d1, float& d2, float& d3,
    uint4 wv, uint4 x0, uint4 x1
) {
    st_mma_m16n8k16_f16(d0, d1, d2, d3, x0.x, 0u, x0.y, 0u,
        decode_fp8x2_half2_bits(static_cast<uint16_t>(wv.x & 0xFFFFu)),
        decode_fp8x2_half2_bits(static_cast<uint16_t>(wv.x >> 16)), d0, d1, d2, d3);
    st_mma_m16n8k16_f16(d0, d1, d2, d3, x0.z, 0u, x0.w, 0u,
        decode_fp8x2_half2_bits(static_cast<uint16_t>(wv.y & 0xFFFFu)),
        decode_fp8x2_half2_bits(static_cast<uint16_t>(wv.y >> 16)), d0, d1, d2, d3);
    st_mma_m16n8k16_f16(d0, d1, d2, d3, x1.x, 0u, x1.y, 0u,
        decode_fp8x2_half2_bits(static_cast<uint16_t>(wv.z & 0xFFFFu)),
        decode_fp8x2_half2_bits(static_cast<uint16_t>(wv.z >> 16)), d0, d1, d2, d3);
    st_mma_m16n8k16_f16(d0, d1, d2, d3, x1.z, 0u, x1.w, 0u,
        decode_fp8x2_half2_bits(static_cast<uint16_t>(wv.w & 0xFFFFu)),
        decode_fp8x2_half2_bits(static_cast<uint16_t>(wv.w >> 16)), d0, d1, d2, d3);
}

// Grid: (ceil(n_rows / 8), 1, 1), Block: KW * 32 (KW <= 8),
// Dynamic SMEM: `m_rows * (min(512, k_cols) + 8) * 2` bytes.
extern "C" __global__ __launch_bounds__(256, 4) void smalltide_gemv_fp8_swiglu_xstream_kw(
    float* __restrict__ y,
    const float* __restrict__ g_in,
    const float* __restrict__ u_in,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scale,
    uint32_t m_rows,
    uint32_t n_rows,
    uint32_t k_cols
) {
    extern __shared__ __align__(16) uint16_t xs[];
    __shared__ float2 s_red[8][32];
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t kw = blockDim.x >> 5;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t n0 = blockIdx.x * 8u;
    if (n0 >= n_rows) return;
    const bool n_ok = n0 + g < n_rows;
    const uint8_t* w_base = w_fp8 + static_cast<size_t>(n_ok ? n0 + g : 0u) * k_cols;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    const uint32_t k_chunk_cap = FP8_X_KCHUNK;

    auto silu_f32_fn = [](float x) -> float {
        return x / (1.0f + expf(-x));
    };

    if (m_rows <= 8u) {
        const bool r_ok = g < m_rows;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (uint32_t kc = 0u; kc < k_cols; kc += k_chunk_cap) {
            const uint32_t kc_len = min(k_chunk_cap, k_cols - kc);
            const uint32_t k_stride = kc_len + 8u;
            const uint32_t spans = kc_len >> 6;
            const uint4* w = reinterpret_cast<const uint4*>(w_base + kc) + t;

            uint4 wv0[FP8_KW_PIPE];
            #pragma unroll
            for (uint32_t j = 0u; j < FP8_KW_PIPE; ++j) {
                uint32_t sp = warp + j * kw;
                wv0[j] = (n_ok && sp < spans) ? __ldg(w + (sp << 2)) : z4;
            }
            const uint32_t units_per_row = kc_len >> 2;
            for (uint32_t r = 0u; r < m_rows; ++r) {
                const float4* gsrc = reinterpret_cast<const float4*>(g_in + static_cast<size_t>(r) * k_cols + kc);
                const float4* usrc = reinterpret_cast<const float4*>(u_in + static_cast<size_t>(r) * k_cols + kc);
                uint2* xdst = reinterpret_cast<uint2*>(xs + static_cast<size_t>(r) * k_stride);
                for (uint32_t c = tid; c < units_per_row; c += blockDim.x) {
                    float4 gv = __ldg(gsrc + c);
                    float4 uv = __ldg(usrc + c);
                    float a = silu_f32_fn(gv.x) * uv.x;
                    float b = silu_f32_fn(gv.y) * uv.y;
                    float cc = silu_f32_fn(gv.z) * uv.z;
                    float d = silu_f32_fn(gv.w) * uv.w;
                    xdst[c] = make_uint2(pack_f16x2_rn(a, b), pack_f16x2_rn(cc, d));
                }
            }
            __syncthreads();
            const uint4* xr = reinterpret_cast<const uint4*>(xs + static_cast<size_t>(r_ok ? g : 0u) * k_stride) + (t << 1);
            const uint32_t step = FP8_KW_PIPE * kw;
            uint4 wv1[FP8_KW_PIPE];
            for (uint32_t s0 = warp; s0 < spans; s0 += 2u * step) {
                if (s0 + step < spans) {
                    #pragma unroll
                    for (uint32_t j = 0u; j < FP8_KW_PIPE; ++j) {
                        uint32_t sp = s0 + step + j * kw;
                        wv1[j] = (n_ok && sp < spans) ? __ldg(w + (sp << 2)) : z4;
                    }
                }
                #pragma unroll
                for (uint32_t j = 0u; j < FP8_KW_PIPE; ++j) {
                    uint32_t sp = s0 + j * kw;
                    if (sp >= spans) break;
                    uint4 x0 = r_ok ? xr[(sp << 3) + 0u] : z4;
                    uint4 x1 = r_ok ? xr[(sp << 3) + 1u] : z4;
                    st_fp8_mma_4x(d0, d1, d2, d3, wv0[j], x0, x1);
                }
                if (s0 + step >= spans) break;
                if (s0 + 2u * step < spans) {
                    #pragma unroll
                    for (uint32_t j = 0u; j < FP8_KW_PIPE; ++j) {
                        uint32_t sp = s0 + 2u * step + j * kw;
                        wv0[j] = (n_ok && sp < spans) ? __ldg(w + (sp << 2)) : z4;
                    }
                }
                #pragma unroll
                for (uint32_t j = 0u; j < FP8_KW_PIPE; ++j) {
                    uint32_t sp = s0 + step + j * kw;
                    if (sp >= spans) break;
                    uint4 x0 = r_ok ? xr[(sp << 3) + 0u] : z4;
                    uint4 x1 = r_ok ? xr[(sp << 3) + 1u] : z4;
                    st_fp8_mma_4x(d0, d1, d2, d3, wv1[j], x0, x1);
                }
            }
            if (kc + k_chunk_cap < k_cols) __syncthreads();
        }
        if (kw > 1u) {
            if (warp > 0u) s_red[warp][lane] = make_float2(d0, d1);
            __syncthreads();
            if (warp != 0u) return;
            for (uint32_t w = 1u; w < kw; ++w) {
                float2 r = s_red[w][lane];
                d0 += r.x;
                d1 += r.y;
            }
        }
        if (r_ok) {
            const uint32_t c0 = n0 + t * 2u;
            const uint32_t c1 = c0 + 1u;
            float* yr = y + static_cast<size_t>(g) * n_rows;
            if (c0 < n_rows) yr[c0] = d0 * (row_scale ? __ldg(row_scale + c0) : 1.0f);
            if (c1 < n_rows) yr[c1] = d1 * (row_scale ? __ldg(row_scale + c1) : 1.0f);
        }
        return;
    }

    // Wave 7B.1: Multi-row path (9..48 rows, single weight pass!) using 3x m16n8k16 accumulators.
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    float c0a = 0.0f, c1a = 0.0f, c2a = 0.0f, c3a = 0.0f;
    const bool ok_t0a = (g < m_rows), ok_t0b = (g + 8u < m_rows);
    const bool ok_t1a = (g + 16u < m_rows), ok_t1b = (g + 24u < m_rows);
    const bool ok_t2a = (g + 32u < m_rows), ok_t2b = (g + 40u < m_rows);
    const bool use_t1 = (m_rows > 16u);
    const bool use_t2 = (m_rows > 32u);

    auto mma_fp8_16x8 = [](float& d0_, float& d1_, float& d2_, float& d3_,
                           uint4 wv, uint4 xa0, uint4 xa1, uint4 xb0, uint4 xb1) {
        st_mma_m16n8k16_f16(d0_, d1_, d2_, d3_, xa0.x, xb0.x, xa0.y, xb0.y,
            decode_fp8x2_half2_bits(static_cast<uint16_t>(wv.x & 0xFFFFu)),
            decode_fp8x2_half2_bits(static_cast<uint16_t>(wv.x >> 16)), d0_, d1_, d2_, d3_);
        st_mma_m16n8k16_f16(d0_, d1_, d2_, d3_, xa0.z, xb0.z, xa0.w, xb0.w,
            decode_fp8x2_half2_bits(static_cast<uint16_t>(wv.y & 0xFFFFu)),
            decode_fp8x2_half2_bits(static_cast<uint16_t>(wv.y >> 16)), d0_, d1_, d2_, d3_);
        st_mma_m16n8k16_f16(d0_, d1_, d2_, d3_, xa1.x, xb1.x, xa1.y, xb1.y,
            decode_fp8x2_half2_bits(static_cast<uint16_t>(wv.z & 0xFFFFu)),
            decode_fp8x2_half2_bits(static_cast<uint16_t>(wv.z >> 16)), d0_, d1_, d2_, d3_);
        st_mma_m16n8k16_f16(d0_, d1_, d2_, d3_, xa1.z, xb1.z, xa1.w, xb1.w,
            decode_fp8x2_half2_bits(static_cast<uint16_t>(wv.w & 0xFFFFu)),
            decode_fp8x2_half2_bits(static_cast<uint16_t>(wv.w >> 16)), d0_, d1_, d2_, d3_);
    };

    for (uint32_t kc = 0u; kc < k_cols; kc += k_chunk_cap) {
        const uint32_t kc_len = min(k_chunk_cap, k_cols - kc);
        const uint32_t k_stride = kc_len + 8u;
        const uint32_t spans = kc_len >> 6;
        const uint4* w = reinterpret_cast<const uint4*>(w_base + kc) + t;
        const uint32_t units_per_row = kc_len >> 2;
        for (uint32_t r = 0u; r < m_rows; ++r) {
            const float4* gsrc = reinterpret_cast<const float4*>(g_in + static_cast<size_t>(r) * k_cols + kc);
            const float4* usrc = reinterpret_cast<const float4*>(u_in + static_cast<size_t>(r) * k_cols + kc);
            uint2* xdst = reinterpret_cast<uint2*>(xs + static_cast<size_t>(r) * k_stride);
            for (uint32_t c = tid; c < units_per_row; c += blockDim.x) {
                float4 gv = __ldg(gsrc + c);
                float4 uv = __ldg(usrc + c);
                float a = silu_f32_fn(gv.x) * uv.x;
                float b = silu_f32_fn(gv.y) * uv.y;
                float cc = silu_f32_fn(gv.z) * uv.z;
                float d = silu_f32_fn(gv.w) * uv.w;
                xdst[c] = make_uint2(pack_f16x2_rn(a, b), pack_f16x2_rn(cc, d));
            }
        }
        __syncthreads();
        const uint4* x0a = reinterpret_cast<const uint4*>(xs + static_cast<size_t>(ok_t0a ? g : 0u) * k_stride) + (t << 1);
        const uint4* x0b = reinterpret_cast<const uint4*>(xs + static_cast<size_t>(ok_t0b ? (g + 8u) : 0u) * k_stride) + (t << 1);
        const uint4* x1a = reinterpret_cast<const uint4*>(xs + static_cast<size_t>(ok_t1a ? (g + 16u) : 0u) * k_stride) + (t << 1);
        const uint4* x1b = reinterpret_cast<const uint4*>(xs + static_cast<size_t>(ok_t1b ? (g + 24u) : 0u) * k_stride) + (t << 1);
        const uint4* x2a = reinterpret_cast<const uint4*>(xs + static_cast<size_t>(ok_t2a ? (g + 32u) : 0u) * k_stride) + (t << 1);
        const uint4* x2b = reinterpret_cast<const uint4*>(xs + static_cast<size_t>(ok_t2b ? (g + 40u) : 0u) * k_stride) + (t << 1);
        for (uint32_t sp = warp; sp < spans; sp += kw) {
            uint4 wv = n_ok ? __ldg(w + (sp << 2)) : z4;
            uint32_t off = sp << 3;
            mma_fp8_16x8(a0, a1, a2, a3, wv,
                ok_t0a ? x0a[off] : z4, ok_t0a ? x0a[off + 1u] : z4,
                ok_t0b ? x0b[off] : z4, ok_t0b ? x0b[off + 1u] : z4);
            if (use_t1) {
                mma_fp8_16x8(b0, b1, b2, b3, wv,
                    ok_t1a ? x1a[off] : z4, ok_t1a ? x1a[off + 1u] : z4,
                    ok_t1b ? x1b[off] : z4, ok_t1b ? x1b[off + 1u] : z4);
            }
            if (use_t2) {
                mma_fp8_16x8(c0a, c1a, c2a, c3a, wv,
                    ok_t2a ? x2a[off] : z4, ok_t2a ? x2a[off + 1u] : z4,
                    ok_t2b ? x2b[off] : z4, ok_t2b ? x2b[off + 1u] : z4);
            }
        }
        if (kc + k_chunk_cap < k_cols) __syncthreads();
    }
    const uint32_t col0 = n0 + t * 2u;
    const uint32_t col1 = col0 + 1u;
    const float sc0 = (col0 < n_rows) ? (row_scale ? __ldg(row_scale + col0) : 1.0f) : 0.0f;
    const float sc1 = (col1 < n_rows) ? (row_scale ? __ldg(row_scale + col1) : 1.0f) : 0.0f;
    auto reduce_and_store = [&](float& v0, float& v1, float& v2, float& v3, uint32_t ra, uint32_t rb, bool oka, bool okb) {
        if (kw > 1u) {
            if (warp > 0u) s_red[warp][lane] = make_float2(v0, v1);
            __syncthreads();
            if (warp == 0u) {
                for (uint32_t w = 1u; w < kw; ++w) {
                    float2 r = s_red[w][lane];
                    v0 += r.x; v1 += r.y;
                }
            }
            __syncthreads();
            if (warp > 0u) s_red[warp][lane] = make_float2(v2, v3);
            __syncthreads();
            if (warp == 0u) {
                for (uint32_t w = 1u; w < kw; ++w) {
                    float2 r = s_red[w][lane];
                    v2 += r.x; v3 += r.y;
                }
            }
            __syncthreads();
        }
        if (warp == 0u) {
            if (oka) {
                float* yr = y + static_cast<size_t>(ra) * n_rows;
                if (col0 < n_rows) yr[col0] = v0 * sc0;
                if (col1 < n_rows) yr[col1] = v1 * sc1;
            }
            if (okb) {
                float* yr = y + static_cast<size_t>(rb) * n_rows;
                if (col0 < n_rows) yr[col0] = v2 * sc0;
                if (col1 < n_rows) yr[col1] = v3 * sc1;
            }
        }
    };
    reduce_and_store(a0, a1, a2, a3, g, g + 8u, ok_t0a, ok_t0b);
    if (use_t1) reduce_and_store(b0, b1, b2, b3, g + 16u, g + 24u, ok_t1a, ok_t1b);
    if (use_t2) reduce_and_store(c0a, c1a, c2a, c3a, g + 32u, g + 40u, ok_t2a, ok_t2b);
}

// =================================================================================================
// Strict Wave S2A.2: Blackwell 256-bit EFL2 BF16 Multi-GEMV (m_rows <= 8, direct FP32 X, zero cast)
// & Multi-Row Verify-GEMM (m_rows <= 48, pre-cast BF16 X, intra-CTA Split-K, STACK:0 LOCAL:0).
// Handles arbitrary per-segment `n_rows` (including `n_rows = 1` like `shared_expert_gate`).
// =================================================================================================

template <uint32_t N_ROWS, uint32_t KW>
__device__ __forceinline__ void gemv_multi_bf16_efl2_sk_f32_body(GemvMultiArgs a, uint32_t m_rows) {
    uint32_t si = a.n_seg, blk0 = 0u;
    #pragma unroll
    for (uint32_t s = 0u; s < 8u; ++s) {
        if (s < a.n_seg && si == a.n_seg) {
            uint32_t nb = (a.seg[s].n_rows + N_ROWS - 1u) / N_ROWS;
            if (blockIdx.x < blk0 + nb) si = s; else blk0 += nb;
        }
    }
    if (si >= a.n_seg) {
        st_pdl_wait();
        return;
    }
    const GemvSeg sg = a.seg[si];
    const uint32_t local_n0 = (blockIdx.x - blk0) * N_ROWS;
    if (local_n0 >= sg.n_rows) {
        st_pdl_wait();
        return;
    }

    const uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t w_row_idx = local_n0 + (N_ROWS == 4u ? (g & 3u) : g);
    const bool ok_w = (N_ROWS == 4u ? (g < 4u) : true) && (w_row_idx < sg.n_rows);
    const uint32_t k_cols = sg.k_cols;
    const uint16_t* w_row = reinterpret_cast<const uint16_t*>(sg.w) + static_cast<size_t>(ok_w ? w_row_idx : 0u) * k_cols;

    const bool oka = (g < m_rows);
    const float* xr0 = sg.x + static_cast<size_t>(oka ? g : 0u) * k_cols;

    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    constexpr uint32_t k_per = KW * 64u;
    const uint32_t k0 = wid * 64u;
    uint4 wa0 = z4, wb0 = z4;
    if (ok_w && k0 < k_cols) st_ld_nc_efl2_256b_256(w_row + k0 + t * 16u, wa0, wb0);
    st_pdl_wait();

    #pragma unroll 1
    for (uint32_t k = k0; k < k_cols; k += k_per) {
        uint4 wa1 = z4, wb1 = z4;
        if (ok_w && k + k_per < k_cols) st_ld_nc_efl2_256b_256(w_row + k + k_per + t * 16u, wa1, wb1);
        const float4* xp = reinterpret_cast<const float4*>(xr0 + k + t * 16u);
        float4 x0 = oka ? __ldg(xp + 0) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 x1 = oka ? __ldg(xp + 1) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        st_mma_m16n8k16_bf16(c0, c1, c2, c3,
            pack_bf16x2_rne(x0.x, x0.y), 0u, pack_bf16x2_rne(x0.z, x0.w), 0u, wa0.x, wa0.y, c0, c1, c2, c3);
        st_mma_m16n8k16_bf16(c0, c1, c2, c3,
            pack_bf16x2_rne(x1.x, x1.y), 0u, pack_bf16x2_rne(x1.z, x1.w), 0u, wa0.z, wa0.w, c0, c1, c2, c3);
        float4 x2 = oka ? __ldg(xp + 2) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 x3 = oka ? __ldg(xp + 3) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        st_mma_m16n8k16_bf16(c0, c1, c2, c3,
            pack_bf16x2_rne(x2.x, x2.y), 0u, pack_bf16x2_rne(x2.z, x2.w), 0u, wb0.x, wb0.y, c0, c1, c2, c3);
        st_mma_m16n8k16_bf16(c0, c1, c2, c3,
            pack_bf16x2_rne(x3.x, x3.y), 0u, pack_bf16x2_rne(x3.z, x3.w), 0u, wb0.z, wb0.w, c0, c1, c2, c3);
        wa0 = wa1; wb0 = wb1;
    }

    __shared__ float s_red[KW][32][2];
    s_red[wid][lane][0] = c0;
    s_red[wid][lane][1] = c1;
    __syncthreads();
    if (wid != 0u) return;
    if (N_ROWS == 4u && t >= 2u) return;

    float d0 = 0.0f, d1 = 0.0f;
    #pragma unroll
    for (uint32_t w = 0u; w < KW; ++w) {
        d0 += s_red[w][lane][0];
        d1 += s_red[w][lane][1];
    }
    if (oka) {
        const uint32_t col0 = local_n0 + t * 2u, col1 = col0 + 1u;
        float* yr = sg.y + static_cast<size_t>(g) * sg.n_rows;
        if (col0 < sg.n_rows) yr[col0] = d0;
        if (col1 < sg.n_rows) yr[col1] = d1;
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_gemv_multi_bf16_efl2_n8_sk8_f32(
    GemvMultiArgs a, uint32_t m_rows
) { gemv_multi_bf16_efl2_sk_f32_body<8u, 8u>(a, m_rows); }

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_gemv_multi_bf16_efl2_n4_sk8_f32(
    GemvMultiArgs a, uint32_t m_rows
) { gemv_multi_bf16_efl2_sk_f32_body<4u, 8u>(a, m_rows); }

extern "C" __global__ __launch_bounds__(128, 4) void smalltide_gemv_multi_bf16_efl2_n8_sk4_f32(
    GemvMultiArgs a, uint32_t m_rows
) { gemv_multi_bf16_efl2_sk_f32_body<8u, 4u>(a, m_rows); }

// Multi-row BF16 verify GEMM (`m_rows = 9..48`), pre-cast BF16 activations in `sg.x`,
// 256-bit EFL2 weight streaming + intra-CTA Split-K (`KW = 4` or `8`), arbitrary per-segment `n_rows`.
template <uint32_t NT_M, uint32_t KW, bool LAST_HALF = false>
__device__ __forceinline__ void gemm_bf16_verify_n8_sk_body(GemvMultiArgs a, uint32_t m_rows) {
    uint32_t si = a.n_seg, blk0 = 0u;
    #pragma unroll
    for (uint32_t s = 0u; s < 8u; ++s) {
        if (s < a.n_seg && si == a.n_seg) {
            uint32_t nb = (a.seg[s].n_rows + 7u) >> 3;
            if (blockIdx.x < blk0 + nb) si = s; else blk0 += nb;
        }
    }
    if (si >= a.n_seg) {
        st_pdl_wait();
        return;
    }
    const GemvSeg sg = a.seg[si];
    const uint32_t local_n0 = (blockIdx.x - blk0) * 8u;
    if (local_n0 >= sg.n_rows) {
        st_pdl_wait();
        return;
    }

    const uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t nr = local_n0 + g;
    const bool ok_w = (nr < sg.n_rows);
    const uint32_t k_cols = sg.k_cols;
    const uint16_t* w_row = reinterpret_cast<const uint16_t*>(sg.w) + static_cast<size_t>(ok_w ? nr : 0u) * k_cols;
    const uint16_t* x16 = reinterpret_cast<const uint16_t*>(sg.x);

    float c[NT_M][4];
    #pragma unroll
    for (uint32_t mt = 0u; mt < NT_M; ++mt) {
        c[mt][0] = 0.0f; c[mt][1] = 0.0f; c[mt][2] = 0.0f; c[mt][3] = 0.0f;
    }

    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    constexpr uint32_t k_per = KW * 64u;
    const uint32_t k0 = wid * 64u;
    uint4 wa0 = z4, wb0 = z4;
    if (ok_w && k0 < k_cols) st_ld_nc_efl2_256b_256(w_row + k0 + t * 16u, wa0, wb0);
    st_pdl_wait();

    #pragma unroll 1
    for (uint32_t k = k0; k < k_cols; k += k_per) {
        uint4 wa1 = z4, wb1 = z4;
        if (ok_w && k + k_per < k_cols) st_ld_nc_efl2_256b_256(w_row + k + k_per + t * 16u, wa1, wb1);
        const uint32_t koff = k + t * 16u;
        #pragma unroll
        for (uint32_t mt = 0u; mt < NT_M; ++mt) {
            uint32_t ra = mt * 16u + g;
            uint32_t rb = ra + 8u;
            bool oka = (ra < m_rows);
            bool okb = !(LAST_HALF && mt == NT_M - 1u) && (rb < m_rows);
            const uint16_t* xra = x16 + static_cast<size_t>(oka ? ra : 0u) * k_cols + koff;
            const uint16_t* xrb = x16 + static_cast<size_t>(okb ? rb : 0u) * k_cols + koff;
            uint4 xa = oka ? __ldg(reinterpret_cast<const uint4*>(xra)) : z4;
            uint4 xb = okb ? __ldg(reinterpret_cast<const uint4*>(xrb)) : z4;
            st_mma_m16n8k16_bf16(c[mt][0], c[mt][1], c[mt][2], c[mt][3],
                xa.x, xb.x, xa.y, xb.y, wa0.x, wa0.y, c[mt][0], c[mt][1], c[mt][2], c[mt][3]);
            st_mma_m16n8k16_bf16(c[mt][0], c[mt][1], c[mt][2], c[mt][3],
                xa.z, xb.z, xa.w, xb.w, wa0.z, wa0.w, c[mt][0], c[mt][1], c[mt][2], c[mt][3]);
            xa = oka ? __ldg(reinterpret_cast<const uint4*>(xra + 8u)) : z4;
            xb = okb ? __ldg(reinterpret_cast<const uint4*>(xrb + 8u)) : z4;
            st_mma_m16n8k16_bf16(c[mt][0], c[mt][1], c[mt][2], c[mt][3],
                xa.x, xb.x, xa.y, xb.y, wb0.x, wb0.y, c[mt][0], c[mt][1], c[mt][2], c[mt][3]);
            st_mma_m16n8k16_bf16(c[mt][0], c[mt][1], c[mt][2], c[mt][3],
                xa.z, xb.z, xa.w, xb.w, wb0.z, wb0.w, c[mt][0], c[mt][1], c[mt][2], c[mt][3]);
        }
        wa0 = wa1; wb0 = wb1;
    }

    __shared__ float s_red[KW][32][4];
    const uint32_t col0 = local_n0 + t * 2u, col1 = col0 + 1u;
    #pragma unroll
    for (uint32_t mt = 0u; mt < NT_M; ++mt) {
        s_red[wid][lane][0] = c[mt][0];
        s_red[wid][lane][1] = c[mt][1];
        s_red[wid][lane][2] = c[mt][2];
        s_red[wid][lane][3] = c[mt][3];
        __syncthreads();
        if (wid == 0u) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < KW; ++w) {
                d0 += s_red[w][lane][0]; d1 += s_red[w][lane][1];
                d2 += s_red[w][lane][2]; d3 += s_red[w][lane][3];
            }
            uint32_t ra = mt * 16u + g;
            uint32_t rb = ra + 8u;
            if (ra < m_rows) {
                float* yr = sg.y + static_cast<size_t>(ra) * sg.n_rows;
                if (col0 < sg.n_rows) yr[col0] = d0;
                if (col1 < sg.n_rows) yr[col1] = d1;
            }
            if (!(LAST_HALF && mt == NT_M - 1u) && rb < m_rows) {
                float* yr = sg.y + static_cast<size_t>(rb) * sg.n_rows;
                if (col0 < sg.n_rows) yr[col0] = d2;
                if (col1 < sg.n_rows) yr[col1] = d3;
            }
        }
        if (mt + 1u < NT_M) __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_gemm_bf16_verify_n8_sk8_m16(
    GemvMultiArgs a, uint32_t m_rows
) { gemm_bf16_verify_n8_sk_body<1u, 8u, false>(a, m_rows); }

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_gemm_bf16_verify_n8_sk8_m32(
    GemvMultiArgs a, uint32_t m_rows
) { gemm_bf16_verify_n8_sk_body<2u, 8u, false>(a, m_rows); }

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_gemm_bf16_verify_n8_sk8_m40(
    GemvMultiArgs a, uint32_t m_rows
) { gemm_bf16_verify_n8_sk_body<3u, 8u, true>(a, m_rows); }

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_gemm_bf16_verify_n8_sk8_m48(
    GemvMultiArgs a, uint32_t m_rows
) { gemm_bf16_verify_n8_sk_body<3u, 8u, false>(a, m_rows); }

extern "C" __global__ __launch_bounds__(128, 4) void smalltide_gemm_bf16_verify_n8_sk4_m16(
    GemvMultiArgs a, uint32_t m_rows
) { gemm_bf16_verify_n8_sk_body<1u, 4u, false>(a, m_rows); }

extern "C" __global__ __launch_bounds__(128, 4) void smalltide_gemm_bf16_verify_n8_sk4_m32(
    GemvMultiArgs a, uint32_t m_rows
) { gemm_bf16_verify_n8_sk_body<2u, 4u, false>(a, m_rows); }

extern "C" __global__ __launch_bounds__(128, 4) void smalltide_gemm_bf16_verify_n8_sk4_m40(
    GemvMultiArgs a, uint32_t m_rows
) { gemm_bf16_verify_n8_sk_body<3u, 4u, true>(a, m_rows); }

extern "C" __global__ __launch_bounds__(128, 4) void smalltide_gemm_bf16_verify_n8_sk4_m48(
    GemvMultiArgs a, uint32_t m_rows
) { gemm_bf16_verify_n8_sk_body<3u, 4u, false>(a, m_rows); }
