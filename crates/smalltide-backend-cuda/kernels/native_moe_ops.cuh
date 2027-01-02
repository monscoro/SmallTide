// Blackwell (sm_120a) native block-scaled tensor-core MoE for chunked prefill.
//
// Inkling 2 Mini's expert weights are NVFP4 (E2M1 values, one FP8 E4M3 scale per 16 inputs, one f32
// outer scale per expert) and its quantization config asks for the expert inputs in the same format
// (`required_activation_quantization`: nvfp4_e2m1, block 16, E4M3 scales, per-token amax,
// four-over-six scale selection by mean absolute error). With both operands in that format one
// `mma.sync.aligned.m16n8k64 ... kind::mxf4nvf4.block_scale.scale_vec::4X` multiplies 16 rows by 8
// outputs over 64 inputs straight from the packed bytes: nothing is decoded, and an instruction does
// 4x the work of the f16 m16n8k16 one at the same instruction rate (measured on an RTX PRO 6000).
//
// Layouts (PTX ISA "Matrix Fragments for mma.m16n8k64", checked against a CPU product on the card):
//   lane = 4 * g + t.  A (rows x k): registers 0 / 2 hold row g, k = 8t.. and 32 + 8t..; registers
//   1 / 3 the same of row g + 8.  B (k x outputs): register 0 / 1 hold output g, k = 8t.. and
//   32 + 8t...  Scales, one byte per 16 k: lane t == 0 supplies row g, lane t == 1 row g + 8 (A);
//   lane t == 0 supplies output g (B).  D: registers 0, 1 = (row g, outputs 2t, 2t + 1); 2, 3 = row g + 8.
//
// Quantized activations are stored in "fragment order": the eight 32-bit words of every 64-input
// step are permuted [0, 4, 1, 5, 2, 6, 3, 7], so lane t reads its two words of a row as one 8-byte load.

#pragma once

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_SPECIFIC__) || defined(ST_NATIVE_MOE_FORCE)
#define ST_HAS_NATIVE_MOE 1

__device__ __forceinline__ void st_mma_nvf4(
    float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb
) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}

// Positive float -> E4M3 code, round to nearest even, saturating at 448 (0x7E).
__device__ __forceinline__ uint32_t st_e4m3_encode_pos(float f) {
    if (!(f > 0.0f)) return 0u;
    if (f >= 448.0f) return 0x7Eu;
    if (f < 0.015625f) {
        uint32_t m = static_cast<uint32_t>(rintf(f * 512.0f)); // subnormal step 2^-9
        return m; // m == 8 is the smallest normal's code (0x08)
    }
    int e = static_cast<int>((__float_as_uint(f) >> 23) & 0xFFu) - 127;
    float mant = f * __uint_as_float(static_cast<uint32_t>(127 - e) << 23); // [1, 2)
    uint32_t m = static_cast<uint32_t>(rintf((mant - 1.0f) * 8.0f));
    uint32_t code = (static_cast<uint32_t>(e + 7) << 3) + m; // m == 8 carries into the exponent
    return code > 0x7Eu ? 0x7Eu : code;
}

__device__ __forceinline__ float st_e4m3_decode_pos(uint32_t c) {
    uint32_t e = c >> 3, m = c & 7u;
    if (e == 0u) return static_cast<float>(m) * 0.001953125f;
    return __uint_as_float(((e + 120u) << 23) | (m << 20));
}

// |v| / scale -> E2M1 magnitude code (0, .5, 1, 1.5, 2, 3, 4, 6), round to nearest even, and its value.
__device__ __forceinline__ uint32_t st_e2m1_code(float a) {
    return static_cast<uint32_t>(a > 0.25f) + static_cast<uint32_t>(a >= 0.75f) + static_cast<uint32_t>(a > 1.25f)
         + static_cast<uint32_t>(a >= 1.75f) + static_cast<uint32_t>(a > 2.5f) + static_cast<uint32_t>(a >= 3.5f)
         + static_cast<uint32_t>(a > 5.0f);
}

__device__ __forceinline__ float st_e2m1_value(uint32_t code) {
    // 0, .5, 1, 1.5, 2, 3, 4, 6 in halves: 0 1 2 3 4 6 8 12
    return static_cast<float>((0xC8643210u >> (code << 2)) & 0xFu) * 0.5f;
}

// Rows of f32 -> NVFP4 (per-row amax -> outer scale amax / 2688, E4M3 scale per 16 values chosen
// between "block max at 6" and "block max at 4" by the lower absolute error, round to nearest).
//   q   [rows][cols / 2] bytes, fragment order      s [rows][cols / 16] E4M3 codes      o [rows] f32
// Grid (rows), block cols / 16 rounded up to whole warps (at most 256: cols <= 4096).
extern "C" __global__ void smalltide_nvfp4_quant_rows(
    uint8_t* __restrict__ q, uint8_t* __restrict__ s, float* __restrict__ o,
    const float* __restrict__ x, uint32_t cols, uint32_t x_stride
) {
    uint32_t row = blockIdx.x, tid = threadIdx.x;
    uint32_t nblk = cols >> 4;
    const float4* xv = reinterpret_cast<const float4*>(x + static_cast<size_t>(row) * x_stride) + (tid << 2);
    float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = v0, v2 = v0, v3 = v0;
    if (tid < nblk) { v0 = xv[0]; v1 = xv[1]; v2 = xv[2]; v3 = xv[3]; }
    float a[16] = {fabsf(v0.x), fabsf(v0.y), fabsf(v0.z), fabsf(v0.w), fabsf(v1.x), fabsf(v1.y), fabsf(v1.z), fabsf(v1.w),
                   fabsf(v2.x), fabsf(v2.y), fabsf(v2.z), fabsf(v2.w), fabsf(v3.x), fabsf(v3.y), fabsf(v3.z), fabsf(v3.w)};
    uint32_t sign = 0u;
    {
        const float sv[16] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w};
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) sign |= (__float_as_uint(sv[i]) >> 31) << i;
    }
    float bmax = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) bmax = fmaxf(bmax, a[i]);
    // row amax
    float m = bmax;
    #pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
    __shared__ float s_m[8];
    if ((tid & 31u) == 0u) s_m[tid >> 5] = m;
    __syncthreads();
    float amax = 0.0f;
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) { if (w < (blockDim.x >> 5)) amax = fmaxf(amax, s_m[w]); }
    float outer = amax * (1.0f / 2688.0f);
    if (tid == 0u) o[row] = outer;
    if (tid >= nblk) return;
    float inv_outer = outer > 0.0f ? 1.0f / outer : 0.0f;
    uint32_t c6 = st_e4m3_encode_pos(bmax * (1.0f / 6.0f) * inv_outer);
    uint32_t c4 = st_e4m3_encode_pos(bmax * 0.25f * inv_outer);
    float s6 = st_e4m3_decode_pos(c6) * outer, s4 = st_e4m3_decode_pos(c4) * outer;
    float r6 = s6 > 0.0f ? 1.0f / s6 : 0.0f, r4 = s4 > 0.0f ? 1.0f / s4 : 0.0f;
    uint32_t lo6 = 0u, hi6 = 0u, lo4 = 0u, hi4 = 0u;
    float e6 = 0.0f, e4 = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) {
        uint32_t sg = ((sign >> i) & 1u) << 3;
        uint32_t k6 = st_e2m1_code(a[i] * r6), k4 = st_e2m1_code(a[i] * r4);
        e6 += fabsf(a[i] - st_e2m1_value(k6) * s6);
        e4 += fabsf(a[i] - st_e2m1_value(k4) * s4);
        if (i < 8u) { lo6 |= (k6 | sg) << (4u * i); lo4 |= (k4 | sg) << (4u * i); }
        else { hi6 |= (k6 | sg) << (4u * (i - 8u)); hi4 |= (k4 | sg) << (4u * (i - 8u)); }
    }
    bool use4 = e4 < e6;
    uint32_t lo = use4 ? lo4 : lo6, hi = use4 ? hi4 : hi6;
    // words 2 * tid and 2 * tid + 1 of the row -> fragment order inside the 64-input step
    uint32_t step = tid >> 2, j0 = (tid & 3u) << 1; // word index in the step: j0, j0 + 1
    uint32_t p0 = j0 < 4u ? (j0 << 1) : (((j0 - 4u) << 1) | 1u);
    uint32_t j1 = j0 + 1u;
    uint32_t p1 = j1 < 4u ? (j1 << 1) : (((j1 - 4u) << 1) | 1u);
    uint32_t* qw = reinterpret_cast<uint32_t*>(q + static_cast<size_t>(row) * (cols >> 1)) + (step << 3);
    qw[p0] = lo;
    qw[p1] = hi;
    s[static_cast<size_t>(row) * nblk + tid] = static_cast<uint8_t>(use4 ? c4 : c6);
}

// ---------------------------------------------------------------------------
// Staged tile kernel.  A block multiplies ROWS rows (pairs of one expert) by OUTS outputs:
// WR x WN warps, each 64 rows x 32 outputs (16 mma per 64-input step, 64 accumulator registers).
// The operands (rows: 32 bytes + 4 scale bytes per step, outputs the same) are copied from
// global memory into a ring of shared-memory stages with cp.async, a stage ahead:
// the tensor cores read low-latency shared memory while the next steps' weights are already on
// their way (one step in flight is latency-bound: a round trip to DRAM per step), and a weight
// byte crosses from DRAM once per ROWS pairs.
// ---------------------------------------------------------------------------
#ifndef ST_NVF4_WR
#define ST_NVF4_WR 2
#endif
#ifndef ST_NVF4_WN
#define ST_NVF4_WN 4
#endif
#define ST_NVF4_ROWS (ST_NVF4_WR * 64)
#define ST_NVF4_OUTS (ST_NVF4_WN * 32)
#define ST_NVF4_THREADS (ST_NVF4_WR * ST_NVF4_WN * 32)

#ifndef ST_NVF4_DEPTH
#define ST_NVF4_DEPTH 2 // shared-memory stages of two steps each (one in flight + the one being multiplied)
#endif

// How the operands are copied matters as much as how many bytes: a warp-wide copy that reads 64
// contiguous bytes of 8 rows runs at the DRAM limit of this card (~1.6 TB/s), one that reads 32
// bytes of 16 rows at a third of it (measured). So a stage holds TWO 64-input steps (64 bytes per
// row / output, four 16-byte copies by four neighbouring threads) and the weights' scale codes
// are staged 16 steps at a time (64 bytes per output, eight 8-byte copies).
struct StNvf4Smem {
    uint8_t ad[ST_NVF4_DEPTH][ST_NVF4_ROWS * 64]; // rows' fragment-order nibbles of two steps
    uint8_t bd[ST_NVF4_DEPTH][ST_NVF4_OUTS * 64]; // outputs' weight nibbles of two steps
    uint32_t as[ST_NVF4_DEPTH][ST_NVF4_ROWS * 2]; // 4 scale codes per row and step
    uint8_t bs[2][ST_NVF4_OUTS * 32];             // 4 scale codes per output and step, 8 steps (8 KiB)
    uint32_t pair[ST_NVF4_ROWS];
};
static_assert(sizeof(StNvf4Smem) == 43520, "StNvf4Smem size mismatch");

// a / a_s: quantized rows and their scales (row = pair >> a_shift); w / w_s: this block's first
// weight row and scale row.  c: [4 groups][4 tiles][4] accumulators of this warp.
// `steps` (64-input steps) must be even.
__device__ __forceinline__ void st_cp_async16_ef(void* smem_dst, const void* src) {
    // Workaround ptxas sm_121a miscompile emitting LDGSTS [Rn+UR0+0x4000], desc[UR1] (CUresult=715)
    // when L2::cache_hint is used in the unrolled st_nvf4_staged prologue.
    uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(sa), "l"(src) : "memory");
}

template <bool A_CONTIG = false, bool PER_STEP_MO = false, bool WEIGHT_EF = false>
__device__ __forceinline__ void st_nvf4_staged(
    float (&c)[4][4][4], StNvf4Smem& sm,
    const uint8_t* __restrict__ a, size_t a_stride, const uint8_t* __restrict__ a_s, size_t as_stride, uint32_t a_shift,
    const uint8_t* __restrict__ w, size_t w_stride, const uint8_t* __restrict__ w_s, size_t ws_stride,
    uint32_t steps, uint32_t np, uint32_t a_base = 0u, const float* __restrict__ a_outer = nullptr
) {
    const uint32_t D = ST_NVF4_DEPTH;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    const uint32_t wr = warp / ST_NVF4_WN, wn = warp % ST_NVF4_WN;
    const uint32_t rows_used = min(static_cast<uint32_t>(ST_NVF4_ROWS), (np + 15u) & ~15u);
    const bool active = wr * 64u < np;
    const uint32_t n_groups = active ? min(4u, (np + 15u) / 16u - wr * 4u) : 0u;
    const uint32_t n_super = steps >> 1;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) { c[r][j][0] = 0.0f; c[r][j][1] = 0.0f; c[r][j][2] = 0.0f; c[r][j][3] = 0.0f; }
    }
    // Stage `sp` (steps 2 sp and 2 sp + 1); with it the weight scales of steps 16 q .. 16 q + 15
    // when the stage starts such a run.
    auto stage = [&](uint32_t sp) {
        const uint32_t b = sp % D;
        for (uint32_t u = tid; u < 4u * ST_NVF4_ROWS; u += ST_NVF4_THREADS) {
            uint32_t row = u >> 2, part = (u & 3u) << 4;
            if (row < rows_used)
                st_cp_async16(&sm.ad[b][row * 64u + (part ^ ((row & 3u) << 4))], a + static_cast<size_t>(A_CONTIG ? (a_base + min(row, np - 1u)) : (sm.pair[row] >> a_shift)) * a_stride + sp * 64u + part);
        }
        for (uint32_t u = tid; u < ST_NVF4_ROWS; u += ST_NVF4_THREADS) {
            if (u < rows_used)
                st_cp_async8(&sm.as[b][u * 2u], a_s + static_cast<size_t>(A_CONTIG ? (a_base + min(u, np - 1u)) : (sm.pair[u] >> a_shift)) * as_stride + sp * 8u);
        }
        for (uint32_t u = tid; u < 4u * ST_NVF4_OUTS; u += ST_NVF4_THREADS) {
            uint32_t out = u >> 2, part = (u & 3u) << 4;
            uint32_t b_part = part ^ ((out & 3u) << 4);
            if constexpr (WEIGHT_EF) {
                st_cp_async16_ef(&sm.bd[b][out * 64u + b_part], w + static_cast<size_t>(out) * w_stride + sp * 64u + part);
            } else {
                st_cp_async16(&sm.bd[b][out * 64u + b_part], w + static_cast<size_t>(out) * w_stride + sp * 64u + part);
            }
        }
        if ((sp & 3u) == 0u) {
            const uint32_t q = sp >> 2;
            for (uint32_t u = tid; u < 4u * ST_NVF4_OUTS; u += ST_NVF4_THREADS) {
                uint32_t out = u >> 2, part = (u & 3u) << 3;
                if (q * 32u + part + 8u <= ws_stride)
                    st_cp_async8(&sm.bs[q & 1u][out * 32u + part], w_s + static_cast<size_t>(out) * ws_stride + q * 32u + part);
            }
        }
        st_cp_async_commit();
    };
    // Stages 0 .. D - 2 start now; stage sp then issues stage sp + D - 1 into the buffer stage
    // sp - 1 multiplied from (free: every warp has passed the barrier since).
    for (uint32_t sp = 0u; sp < min(D - 1u, n_super); ++sp) stage(sp);
    for (uint32_t sp = 0u; sp < n_super; ++sp) {
        const uint32_t b = sp % D;
        st_cp_async_wait(min(D - 2u, n_super - 1u - sp)); // this thread's part of stage sp has landed
        __syncthreads();                                  // ... and everybody's
        if (sp + D - 1u < n_super) stage(sp + D - 1u);
        if (active) {
            #pragma unroll
            for (uint32_t half = 0u; half < 2u; ++half) {
                const uint32_t st = 2u * sp + half;
                uint32_t b0[4], b1[4], sb[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t out = wn * 32u + 8u * j + g;
                    uint32_t bsw = (out & 3u) << 4;
                    const uint8_t* wrow = &sm.bd[b][out * 64u];
                    b0[j] = *reinterpret_cast<const uint32_t*>(wrow + ((half * 32u) ^ bsw) + t * 4u);
                    b1[j] = *reinterpret_cast<const uint32_t*>(wrow + ((half * 32u + 16u) ^ bsw) + t * 4u);
                    sb[j] = reinterpret_cast<const uint32_t*>(&sm.bs[(st >> 3) & 1u][out * 32u])[st & 7u];
                }
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    if (static_cast<uint32_t>(r) < n_groups) {
                        uint32_t row_lo = wr * 64u + 16u * r + g, row_hi = row_lo + 8u;
                        uint32_t a_off = half * 32u + ((t & 2u) << 3);
                        uint32_t a_sub = (t & 1u) << 3;
                        unsigned long long lo = *reinterpret_cast<const unsigned long long*>(&sm.ad[b][row_lo * 64u + (a_off ^ ((row_lo & 3u) << 4)) + a_sub]);
                        unsigned long long hi = *reinterpret_cast<const unsigned long long*>(&sm.ad[b][row_hi * 64u + (a_off ^ ((row_hi & 3u) << 4)) + a_sub]);
                        uint32_t sa = sm.as[b][(t == 1u ? row_hi : row_lo) * 2u + half];
                        uint32_t a0 = static_cast<uint32_t>(lo), a2 = static_cast<uint32_t>(lo >> 32);
                        uint32_t a1 = static_cast<uint32_t>(hi), a3 = static_cast<uint32_t>(hi >> 32);
                        if constexpr (PER_STEP_MO) {
                            uint32_t idx_lo = A_CONTIG ? (a_base + min(row_lo, np - 1u)) : (sm.pair[min(row_lo, np - 1u)] >> a_shift);
                            uint32_t idx_hi = A_CONTIG ? (a_base + min(row_hi, np - 1u)) : (sm.pair[min(row_hi, np - 1u)] >> a_shift);
                            float sc_lo = __ldg(a_outer + static_cast<size_t>(idx_lo) * steps + st);
                            float sc_hi = __ldg(a_outer + static_cast<size_t>(idx_hi) * steps + st);
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                                st_mma_nvf4(d, a0, a1, a2, a3, b0[j], b1[j], sa, sb[j]);
                                c[r][j][0] = fmaf(d[0], sc_lo, c[r][j][0]);
                                c[r][j][1] = fmaf(d[1], sc_lo, c[r][j][1]);
                                c[r][j][2] = fmaf(d[2], sc_hi, c[r][j][2]);
                                c[r][j][3] = fmaf(d[3], sc_hi, c[r][j][3]);
                            }
                        } else {
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) st_mma_nvf4(c[r][j], a0, a1, a2, a3, b0[j], b1[j], sa, sb[j]);
                        }
                    }
                }
            }
        }
    }
}

// Gate / up projection + SiTU of one expert for up to ST_NVF4_ROWS pairs of a work item.
//   work[wi] = (slot, first pair, pair count, -); a pair is row * 8 + k.  xq / xs / xo: the rows'
//   quantized inputs.  mid [pairs][inter] f32.
// Grid (n_work, 2 * inter / ST_NVF4_OUTS), block ST_NVF4_THREADS.
extern "C" __global__ void smalltide_moe_w13_nvf4(
    float* __restrict__ mid, const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, const float* __restrict__ xo,
    const uint8_t* __restrict__ pool, const uint32_t* __restrict__ work, const uint32_t* __restrict__ pairs,
    uint64_t slab_stride, uint32_t hidden, uint32_t inter, float gate_cap, float up_cap
) {
    extern __shared__ __align__(16) uint8_t sm_raw[];
    StNvf4Smem& sm = *reinterpret_cast<StNvf4Smem*>(sm_raw);
    uint32_t wi = blockIdx.x;
    uint32_t slot = work[wi * 4u], p0 = work[wi * 4u + 1u], np = min(work[wi * 4u + 2u], static_cast<uint32_t>(ST_NVF4_ROWS));
    uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    uint32_t wr = warp / ST_NVF4_WN, wn = warp % ST_NVF4_WN;
    if (np == 0u) return;
    for (uint32_t u = tid; u < ST_NVF4_ROWS; u += ST_NVF4_THREADS) sm.pair[u] = pairs[p0 + min(u, np - 1u)];
    __syncthreads();
    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    size_t wst = hidden >> 1, sst = hidden >> 4;
    uint32_t n0 = blockIdx.y * ST_NVF4_OUTS;
    float c[4][4][4];
    st_nvf4_staged(c, sm, xq, wst, xs, sst, 3u,
                   slab + hdr->w13_weight_offset + static_cast<size_t>(n0) * wst, wst,
                   slab + hdr->w13_scale_offset + static_cast<size_t>(n0) * sst, sst, hidden >> 6, np);
    float osc = hdr->w13_outer_scale;
    float osc_u = slab_w3_outer(hdr);
    float gc = slab_plain_swiglu(hdr) ? 0.0f : gate_cap;
    float uc = slab_plain_swiglu(hdr) ? 0.0f : up_cap;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        uint32_t i_lo = wr * 64u + 16u * r + g, i_hi = i_lo + 8u;
        if (i_lo - g >= np) break;
        uint32_t pr_lo = sm.pair[i_lo], pr_hi = sm.pair[i_hi];
        bool v_lo = i_lo < np, v_hi = i_hi < np;
        float s_lo = osc * xo[pr_lo >> 3], s_hi = osc * xo[pr_hi >> 3];
        float su_lo = osc_u * xo[pr_lo >> 3], su_hi = osc_u * xo[pr_hi >> 3];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t rr = ((n0 + wn * 32u + 8u * j) >> 1) + t; // outputs 2 rr (gate), 2 rr + 1 (up)
            if (v_lo) mid[static_cast<size_t>(pr_lo) * inter + rr] = situ_f32(c[r][j][0] * s_lo, c[r][j][1] * su_lo, gc, uc);
            if (v_hi) mid[static_cast<size_t>(pr_hi) * inter + rr] = situ_f32(c[r][j][2] * s_hi, c[r][j][3] * su_hi, gc, uc);
        }
    }
}

// Down projection of one expert, times the pair's routing weight (`route` null: unweighted).  mq / ms / mo: the pairs'
// quantized mid rows.  tmp [pairs][hidden] f32.
// Grid (n_work, hidden / ST_NVF4_OUTS), block ST_NVF4_THREADS.
extern "C" __global__ void smalltide_moe_w2_nvf4(
    float* __restrict__ tmp, const uint8_t* __restrict__ mq, const uint8_t* __restrict__ ms, const float* __restrict__ mo,
    const uint8_t* __restrict__ pool, const uint32_t* __restrict__ work, const uint32_t* __restrict__ pairs,
    const uint32_t* __restrict__ route, uint64_t slab_stride, uint32_t hidden, uint32_t inter
) {
    extern __shared__ __align__(16) uint8_t sm_raw[];
    StNvf4Smem& sm = *reinterpret_cast<StNvf4Smem*>(sm_raw);
    uint32_t wi = blockIdx.x;
    uint32_t slot = work[wi * 4u], p0 = work[wi * 4u + 1u], np = min(work[wi * 4u + 2u], static_cast<uint32_t>(ST_NVF4_ROWS));
    uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    uint32_t wr = warp / ST_NVF4_WN, wn = warp % ST_NVF4_WN;
    if (np == 0u) return;
    for (uint32_t u = tid; u < ST_NVF4_ROWS; u += ST_NVF4_THREADS) sm.pair[u] = pairs[p0 + min(u, np - 1u)];
    __syncthreads();
    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    size_t wst = inter >> 1, sst = inter >> 4;
    uint32_t n0 = blockIdx.y * ST_NVF4_OUTS;
    float c[4][4][4];
    st_nvf4_staged(c, sm, mq, wst, ms, sst, 0u,
                   slab + hdr->w2_weight_offset + static_cast<size_t>(n0) * wst, wst,
                   slab + hdr->w2_scale_offset + static_cast<size_t>(n0) * sst, sst, inter >> 6, np);
    float osc = hdr->w2_outer_scale;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        uint32_t i_lo = wr * 64u + 16u * r + g, i_hi = i_lo + 8u;
        if (i_lo - g >= np) break;
        uint32_t pr_lo = sm.pair[i_lo], pr_hi = sm.pair[i_hi];
        bool v_lo = i_lo < np, v_hi = i_hi < np;
        float s_lo = osc * mo[pr_lo], s_hi = osc * mo[pr_hi];
        if (route != nullptr) {
            s_lo *= __uint_as_float(route[(pr_lo >> 3) * 16u + 8u + (pr_lo & 7u)]);
            s_hi *= __uint_as_float(route[(pr_hi >> 3) * 16u + 8u + (pr_hi & 7u)]);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t n = n0 + wn * 32u + 8u * j + 2u * t;
            if (v_lo) *reinterpret_cast<float2*>(tmp + static_cast<size_t>(pr_lo) * hidden + n) = make_float2(c[r][j][0] * s_lo, c[r][j][1] * s_lo);
            if (v_hi) *reinterpret_cast<float2*>(tmp + static_cast<size_t>(pr_hi) * hidden + n) = make_float2(c[r][j][2] * s_hi, c[r][j][3] * s_hi);
        }
    }
}


__device__ __forceinline__ float st_bf16_to_f32_moe(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

extern "C" __global__ void smalltide_nvfp4_quant_rows_bf16(
    uint8_t* __restrict__ q, uint8_t* __restrict__ s, float* __restrict__ o,
    const uint16_t* __restrict__ x, uint32_t cols, uint32_t stride
) {
    uint32_t row = blockIdx.x, tid = threadIdx.x, nblk = cols >> 4;
    const uint16_t* xr = x + static_cast<size_t>(row) * stride;
    float a[16]; uint32_t sign = 0u; float bmax = 0.0f;
    if (tid < nblk) {
        uint4 r0, r1;
        st_ld_efl2_256b_256(xr + tid * 16u, r0, r1);
        float sv[16] = {
            st_bf16_to_f32_moe(static_cast<uint16_t>(r0.x)),
            st_bf16_to_f32_moe(static_cast<uint16_t>(r0.x >> 16)),
            st_bf16_to_f32_moe(static_cast<uint16_t>(r0.y)),
            st_bf16_to_f32_moe(static_cast<uint16_t>(r0.y >> 16)),
            st_bf16_to_f32_moe(static_cast<uint16_t>(r0.z)),
            st_bf16_to_f32_moe(static_cast<uint16_t>(r0.z >> 16)),
            st_bf16_to_f32_moe(static_cast<uint16_t>(r0.w)),
            st_bf16_to_f32_moe(static_cast<uint16_t>(r0.w >> 16)),
            st_bf16_to_f32_moe(static_cast<uint16_t>(r1.x)),
            st_bf16_to_f32_moe(static_cast<uint16_t>(r1.x >> 16)),
            st_bf16_to_f32_moe(static_cast<uint16_t>(r1.y)),
            st_bf16_to_f32_moe(static_cast<uint16_t>(r1.y >> 16)),
            st_bf16_to_f32_moe(static_cast<uint16_t>(r1.z)),
            st_bf16_to_f32_moe(static_cast<uint16_t>(r1.z >> 16)),
            st_bf16_to_f32_moe(static_cast<uint16_t>(r1.w)),
            st_bf16_to_f32_moe(static_cast<uint16_t>(r1.w >> 16)),
        };
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            float v = sv[i];
            if (signbit(v)) sign |= 1u << i;
            a[i] = fabsf(v);
            bmax = fmaxf(bmax, a[i]);
        }
    }
    float wm = bmax;
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) wm = fmaxf(wm, __shfl_xor_sync(0xFFFFFFFFu, wm, d));
    __shared__ float s_m[4];
    if ((tid & 31u) == 0u) s_m[tid >> 5] = wm;
    __syncthreads();
    float amax = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) amax = fmaxf(amax, s_m[w]);
    float outer = amax * (1.0f / 2688.0f);
    if (tid == 0u) o[row] = outer;
    if (tid >= nblk) return;
    float inv_outer = outer > 0.0f ? 1.0f / outer : 0.0f;
    uint32_t c6 = st_e4m3_encode_pos(bmax * (1.0f / 6.0f) * inv_outer);
    uint32_t c4 = st_e4m3_encode_pos(bmax * 0.25f * inv_outer);
    float s6 = st_e4m3_decode_pos(c6) * outer, s4 = st_e4m3_decode_pos(c4) * outer;
    float r6 = s6 > 0.0f ? 1.0f / s6 : 0.0f, r4 = s4 > 0.0f ? 1.0f / s4 : 0.0f;
    uint32_t lo6 = 0u, hi6 = 0u, lo4 = 0u, hi4 = 0u;
    float e6 = 0.0f, e4 = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) {
        uint32_t sg = ((sign >> i) & 1u) << 3;
        uint32_t k6 = st_e2m1_code(a[i] * r6), k4 = st_e2m1_code(a[i] * r4);
        e6 += fabsf(a[i] - st_e2m1_value(k6) * s6);
        e4 += fabsf(a[i] - st_e2m1_value(k4) * s4);
        if (i < 8u) { lo6 |= (k6 | sg) << (4u * i); lo4 |= (k4 | sg) << (4u * i); }
        else { hi6 |= (k6 | sg) << (4u * (i - 8u)); hi4 |= (k4 | sg) << (4u * (i - 8u)); }
    }
    bool use4 = e4 < e6;
    uint32_t lo = use4 ? lo4 : lo6, hi = use4 ? hi4 : hi6;
    uint32_t step = tid >> 2, j0 = (tid & 3u) << 1;
    uint32_t p0 = j0 < 4u ? (j0 << 1) : (((j0 - 4u) << 1) | 1u);
    uint32_t j1 = j0 + 1u;
    uint32_t p1 = j1 < 4u ? (j1 << 1) : (((j1 - 4u) << 1) | 1u);
    uint32_t* qw = reinterpret_cast<uint32_t*>(q + static_cast<size_t>(row) * (cols >> 1)) + (step << 3);
    qw[p0] = lo;
    qw[p1] = hi;
    s[static_cast<size_t>(row) * nblk + tid] = static_cast<uint8_t>(use4 ? c4 : c6);
}

extern "C" __global__ void smalltide_nvfp4_quant_rows_bf16_512(
    uint8_t* __restrict__ q, uint8_t* __restrict__ s, float* __restrict__ o,
    const uint16_t* __restrict__ x, uint32_t rows
) {
    uint32_t row = blockIdx.x * 8u + (threadIdx.x >> 5);
    uint32_t lane = threadIdx.x & 31u;
    if (row >= rows) return;
    const uint16_t* xr = x + static_cast<size_t>(row) * 512u;
    float a[16]; uint32_t sign = 0u; float bmax = 0.0f;
    uint4 r0, r1;
    st_ld_efl2_256b_256(xr + lane * 16u, r0, r1);
    float sv[16] = {
        st_bf16_to_f32_moe(static_cast<uint16_t>(r0.x)), st_bf16_to_f32_moe(static_cast<uint16_t>(r0.x >> 16)),
        st_bf16_to_f32_moe(static_cast<uint16_t>(r0.y)), st_bf16_to_f32_moe(static_cast<uint16_t>(r0.y >> 16)),
        st_bf16_to_f32_moe(static_cast<uint16_t>(r0.z)), st_bf16_to_f32_moe(static_cast<uint16_t>(r0.z >> 16)),
        st_bf16_to_f32_moe(static_cast<uint16_t>(r0.w)), st_bf16_to_f32_moe(static_cast<uint16_t>(r0.w >> 16)),
        st_bf16_to_f32_moe(static_cast<uint16_t>(r1.x)), st_bf16_to_f32_moe(static_cast<uint16_t>(r1.x >> 16)),
        st_bf16_to_f32_moe(static_cast<uint16_t>(r1.y)), st_bf16_to_f32_moe(static_cast<uint16_t>(r1.y >> 16)),
        st_bf16_to_f32_moe(static_cast<uint16_t>(r1.z)), st_bf16_to_f32_moe(static_cast<uint16_t>(r1.z >> 16)),
        st_bf16_to_f32_moe(static_cast<uint16_t>(r1.w)), st_bf16_to_f32_moe(static_cast<uint16_t>(r1.w >> 16)),
    };
    #pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) {
        if (signbit(sv[i])) sign |= 1u << i;
        a[i] = fabsf(sv[i]);
        bmax = fmaxf(bmax, a[i]);
    }
    float amax = bmax;
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
    float outer = amax * (1.0f / 2688.0f);
    if (lane == 0u) o[row] = outer;
    float inv_outer = outer > 0.0f ? 1.0f / outer : 0.0f;
    uint32_t c6 = st_e4m3_encode_pos(bmax * (1.0f / 6.0f) * inv_outer);
    uint32_t c4 = st_e4m3_encode_pos(bmax * 0.25f * inv_outer);
    float s6 = st_e4m3_decode_pos(c6) * outer, s4 = st_e4m3_decode_pos(c4) * outer;
    float r6 = s6 > 0.0f ? 1.0f / s6 : 0.0f, r4 = s4 > 0.0f ? 1.0f / s4 : 0.0f;
    uint32_t lo6 = 0u, hi6 = 0u, lo4 = 0u, hi4 = 0u;
    float e6 = 0.0f, e4 = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) {
        uint32_t sg = ((sign >> i) & 1u) << 3;
        uint32_t k6 = st_e2m1_code(a[i] * r6), k4 = st_e2m1_code(a[i] * r4);
        e6 += fabsf(a[i] - st_e2m1_value(k6) * s6);
        e4 += fabsf(a[i] - st_e2m1_value(k4) * s4);
        if (i < 8u) { lo6 |= (k6 | sg) << (4u * i); lo4 |= (k4 | sg) << (4u * i); }
        else { hi6 |= (k6 | sg) << (4u * (i - 8u)); hi4 |= (k4 | sg) << (4u * (i - 8u)); }
    }
    bool use4 = e4 < e6;
    uint32_t lo = use4 ? lo4 : lo6, hi = use4 ? hi4 : hi6;
    uint32_t step = lane >> 2, j0 = (lane & 3u) << 1;
    uint32_t p0 = j0 < 4u ? (j0 << 1) : (((j0 - 4u) << 1) | 1u);
    uint32_t j1 = j0 + 1u;
    uint32_t p1 = j1 < 4u ? (j1 << 1) : (((j1 - 4u) << 1) | 1u);
    uint32_t* qw = reinterpret_cast<uint32_t*>(q + static_cast<size_t>(row) * 256u) + (step << 3);
    qw[p0] = lo; qw[p1] = hi;
    s[static_cast<size_t>(row) * 32u + lane] = static_cast<uint8_t>(use4 ? c4 : c6);
}


// Wave 13A.2a: Fused BF16 -> FP8 E4M3FN + NVFP4 (1 single 256-bit EFL2 read of x_mixed_bf16!).
// Specialized for k_cols = 2048 (all 40 mlp_hc blocks): Grid (rows), Block (128).
extern "C" __global__ __launch_bounds__(128, 4) void smalltide_bf16_to_fp8_and_nvfp4_rows(
    uint8_t* __restrict__ x8,
    float* __restrict__ x8_scales,
    uint8_t* __restrict__ q,
    uint8_t* __restrict__ s,
    float* __restrict__ o,
    const uint16_t* __restrict__ x,
    uint32_t rows
) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wid = tid >> 5;
    // 2048 BF16 elements = 4096 B; 128 threads x 32 B = 4096 B (1 EFL2 load per thread!)
    const uint8_t* src_ptr = reinterpret_cast<const uint8_t*>(x + static_cast<size_t>(row) * 2048u) + (tid << 5);
    uint4 r0, r1;
    st_ld_efl2_256b_256(src_ptr, r0, r1);

    float sv[16] = {
        st_bf16_to_f32_moe(static_cast<uint16_t>(r0.x)),
        st_bf16_to_f32_moe(static_cast<uint16_t>(r0.x >> 16)),
        st_bf16_to_f32_moe(static_cast<uint16_t>(r0.y)),
        st_bf16_to_f32_moe(static_cast<uint16_t>(r0.y >> 16)),
        st_bf16_to_f32_moe(static_cast<uint16_t>(r0.z)),
        st_bf16_to_f32_moe(static_cast<uint16_t>(r0.z >> 16)),
        st_bf16_to_f32_moe(static_cast<uint16_t>(r0.w)),
        st_bf16_to_f32_moe(static_cast<uint16_t>(r0.w >> 16)),
        st_bf16_to_f32_moe(static_cast<uint16_t>(r1.x)),
        st_bf16_to_f32_moe(static_cast<uint16_t>(r1.x >> 16)),
        st_bf16_to_f32_moe(static_cast<uint16_t>(r1.y)),
        st_bf16_to_f32_moe(static_cast<uint16_t>(r1.y >> 16)),
        st_bf16_to_f32_moe(static_cast<uint16_t>(r1.z)),
        st_bf16_to_f32_moe(static_cast<uint16_t>(r1.z >> 16)),
        st_bf16_to_f32_moe(static_cast<uint16_t>(r1.w)),
        st_bf16_to_f32_moe(static_cast<uint16_t>(r1.w >> 16)),
    };
    float a[16];
    float bmax = 0.0f;
    uint32_t sign = 0u;
    #pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) {
        a[i] = fabsf(sv[i]);
        bmax = fmaxf(bmax, a[i]);
        sign |= (__float_as_uint(sv[i]) >> 31) << i;
    }
    float m = bmax;
    #pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
    __shared__ float s_m[4];
    if (lane == 0u) s_m[wid] = m;
    __syncthreads();
    float amax = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));

    // Emit FP8 E4M3FN row (16 bytes/thread)
    float fp8_scale = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
    float fp8_inv = (amax > 1e-12f) ? (448.0f / amax) : 0.0f;
    if (tid == 0u) x8_scales[row] = fp8_scale;
#if __CUDA_ARCH__ >= 890
    uint16_t p0, p1, p2, p3, p4, p5, p6, p7;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p0) : "f"(sv[0]*fp8_inv), "f"(sv[1]*fp8_inv));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p1) : "f"(sv[2]*fp8_inv), "f"(sv[3]*fp8_inv));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p2) : "f"(sv[4]*fp8_inv), "f"(sv[5]*fp8_inv));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p3) : "f"(sv[6]*fp8_inv), "f"(sv[7]*fp8_inv));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p4) : "f"(sv[8]*fp8_inv), "f"(sv[9]*fp8_inv));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p5) : "f"(sv[10]*fp8_inv), "f"(sv[11]*fp8_inv));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p6) : "f"(sv[12]*fp8_inv), "f"(sv[13]*fp8_inv));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p7) : "f"(sv[14]*fp8_inv), "f"(sv[15]*fp8_inv));
    uint4 out8 = make_uint4(
        static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
        static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16),
        static_cast<uint32_t>(p4) | (static_cast<uint32_t>(p5) << 16),
        static_cast<uint32_t>(p6) | (static_cast<uint32_t>(p7) << 16)
    );
    reinterpret_cast<uint4*>(x8 + static_cast<size_t>(row) * 2048u)[tid] = out8;
#else
    uint8_t* dst8 = x8 + static_cast<size_t>(row) * 2048u + (tid << 4);
    #pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) dst8[i] = static_cast<uint8_t>(encode_fp8_e4m3fn(sv[i] * fp8_inv));
#endif

    // Emit NVFP4 row (8 packed bytes + 1 E4M3FN block scale/thread)
    float outer = amax * (1.0f / 2688.0f);
    if (tid == 0u) o[row] = outer;
    float inv_outer = outer > 0.0f ? 1.0f / outer : 0.0f;
    uint32_t c6 = st_e4m3_encode_pos(bmax * (1.0f / 6.0f) * inv_outer);
    uint32_t c4 = st_e4m3_encode_pos(bmax * 0.25f * inv_outer);
    float s6 = st_e4m3_decode_pos(c6) * outer, s4 = st_e4m3_decode_pos(c4) * outer;
    float r6 = s6 > 0.0f ? 1.0f / s6 : 0.0f, r4 = s4 > 0.0f ? 1.0f / s4 : 0.0f;
    uint32_t lo6 = 0u, hi6 = 0u, lo4 = 0u, hi4 = 0u;
    float e6 = 0.0f, e4 = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) {
        uint32_t sg = ((sign >> i) & 1u) << 3;
        uint32_t k6 = st_e2m1_code(a[i] * r6), k4 = st_e2m1_code(a[i] * r4);
        e6 += fabsf(a[i] - st_e2m1_value(k6) * s6);
        e4 += fabsf(a[i] - st_e2m1_value(k4) * s4);
        if (i < 8u) { lo6 |= (k6 | sg) << (4u * i); lo4 |= (k4 | sg) << (4u * i); }
        else { hi6 |= (k6 | sg) << (4u * (i - 8u)); hi4 |= (k4 | sg) << (4u * (i - 8u)); }
    }
    bool use4 = e4 < e6;
    uint32_t lo = use4 ? lo4 : lo6, hi = use4 ? hi4 : hi6;
    uint32_t step = tid >> 2, j0 = (tid & 3u) << 1;
    uint32_t qp0 = j0 < 4u ? (j0 << 1) : (((j0 - 4u) << 1) | 1u);
    uint32_t j1 = j0 + 1u;
    uint32_t qp1 = j1 < 4u ? (j1 << 1) : (((j1 - 4u) << 1) | 1u);
    uint32_t* qw = reinterpret_cast<uint32_t*>(q + static_cast<size_t>(row) * 1024u) + (step << 3);
    qw[qp0] = lo;
    qw[qp1] = hi;
    s[static_cast<size_t>(row) * 128u + tid] = static_cast<uint8_t>(use4 ? c4 : c6);
}

extern "C" __global__ __launch_bounds__(ST_NVF4_THREADS, 2) void smalltide_moe_w13_nvf4_contig(
    uint8_t* __restrict__ mq, uint8_t* __restrict__ ms, float* __restrict__ mo,
    const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, const float* __restrict__ xo,
    const uint8_t* __restrict__ pool, const uint32_t* __restrict__ work, const uint32_t* __restrict__ pairs,
    uint64_t slab_stride, uint32_t hidden, uint32_t inter, float gate_cap, float up_cap
) {
    extern __shared__ __align__(16) uint8_t sm_raw[];
    StNvf4Smem& sm = *reinterpret_cast<StNvf4Smem*>(sm_raw);
    uint32_t y_tile = blockIdx.x;
    uint32_t wi = blockIdx.y;
    const uint32_t n_work_13 = gridDim.y;
    if (n_work_13 > 300u) {
        const uint32_t n_y = gridDim.x;
        constexpr uint32_t WI_GRP = 8u;
        const uint32_t linear = blockIdx.y * n_y + blockIdx.x;
        const uint32_t wg_idx = linear / (WI_GRP * n_y);
        const uint32_t in_grp = linear - wg_idx * (WI_GRP * n_y);
        const uint32_t wi_base = wg_idx * WI_GRP;
        const uint32_t wg_len = min(WI_GRP, n_work_13 - wi_base);
        wi = wi_base + (in_grp % wg_len);
        y_tile = in_grp / wg_len;
    }
    uint32_t slot = work[wi * 4u], p0 = work[wi * 4u + 1u], np = min(work[wi * 4u + 2u], static_cast<uint32_t>(ST_NVF4_ROWS));
    uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    uint32_t wr = warp / ST_NVF4_WN, wn = warp % ST_NVF4_WN;
    if (np == 0u) return;
    for (uint32_t u = tid; u < ST_NVF4_ROWS; u += ST_NVF4_THREADS) sm.pair[u] = pairs[p0 + min(u, np - 1u)];
    __syncthreads();
    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    size_t wst = hidden >> 1, sst = hidden >> 4;
    uint32_t n0 = y_tile * ST_NVF4_OUTS;
    float c[4][4][4];
    st_nvf4_staged<false, false, true>(c, sm, xq, wst, xs, sst, 3u,
                                       slab + hdr->w13_weight_offset + static_cast<size_t>(n0) * wst, wst,
                                       slab + hdr->w13_scale_offset + static_cast<size_t>(n0) * sst, sst, hidden >> 6, np);
    float osc = hdr->w13_outer_scale;
    float osc_u = slab_w3_outer(hdr);
    float gc = slab_plain_swiglu(hdr) ? 0.0f : gate_cap;
    float uc = slab_plain_swiglu(hdr) ? 0.0f : up_cap;

    // Stage FULL FP32 SiTU values into sm.ad + sm.bd (32,768 B = 128 x 64 f32; ZERO BF16 rounding!)
    __syncthreads();
    float* s_mid_f = reinterpret_cast<float*>(sm.ad);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        uint32_t i_lo = wr * 64u + 16u * r + g, i_hi = i_lo + 8u;
        if (i_lo - g >= np) break;
        bool v_lo = i_lo < np, v_hi = i_hi < np;
        float s_lo = v_lo ? (osc * xo[sm.pair[i_lo] >> 3]) : 0.0f;
        float s_hi = v_hi ? (osc * xo[sm.pair[i_hi] >> 3]) : 0.0f;
        float su_lo = v_lo ? (osc_u * xo[sm.pair[i_lo] >> 3]) : 0.0f;
        float su_hi = v_hi ? (osc_u * xo[sm.pair[i_hi] >> 3]) : 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t rr_loc = wn * 16u + 4u * j + t;
            if (v_lo) s_mid_f[i_lo * 64u + rr_loc] = situ_f32(c[r][j][0] * s_lo, c[r][j][1] * su_lo, gc, uc);
            if (v_hi) s_mid_f[i_hi * 64u + rr_loc] = situ_f32(c[r][j][2] * s_hi, c[r][j][3] * su_hi, gc, uc);
        }
    }
    __syncthreads();

    // Direct 64-col NVFP4 quant (4 threads/row x 64 rows/iter = 256 threads; fragment-ordered mq/ms/mo!).
    const uint32_t sub = tid & 3u;
    const uint32_t r_base = tid >> 2;
    const uint32_t n_steps = inter >> 6;
    const uint32_t mq_stride_u32 = inter >> 3;
    const uint32_t ms_stride_u32 = inter >> 6;
    const uint32_t j0 = sub << 1, j1 = j0 + 1u;
    const uint32_t fp0 = (j0 < 4u) ? (j0 << 1) : (((j0 - 4u) << 1) | 1u);
    const uint32_t fp1 = (j1 < 4u) ? (j1 << 1) : (((j1 - 4u) << 1) | 1u);
    const uint32_t it_cnt = (np + 63u) >> 6;
    for (uint32_t it = 0u; it < it_cnt; ++it) {
        uint32_t r = r_base + (it << 6);
        bool valid = (r < np);
        float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = v0, v2 = v0, v3 = v0;
        if (valid) {
            const float4* sp4 = reinterpret_cast<const float4*>(s_mid_f + r * 64u) + (sub << 2);
            v0 = sp4[0]; v1 = sp4[1]; v2 = sp4[2]; v3 = sp4[3];
        }
        float sv[16] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w};
        float a[16];
        float bmax = 0.0f;
        uint32_t sign = 0u;
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            a[i] = fabsf(sv[i]);
            bmax = fmaxf(bmax, a[i]);
            sign |= (__float_as_uint(sv[i]) >> 31) << i;
        }
        constexpr float outer = 0.0625f;
        constexpr float inv_outer = 16.0f;
        uint32_t c6 = st_e4m3_encode_pos(bmax * (1.0f / 6.0f) * inv_outer);
        uint32_t c4 = st_e4m3_encode_pos(bmax * 0.25f * inv_outer);
        float s6 = st_e4m3_decode_pos(c6) * outer, s4 = st_e4m3_decode_pos(c4) * outer;
        float r6 = (s6 > 0.0f) ? (1.0f / s6) : 0.0f, r4 = (s4 > 0.0f) ? (1.0f / s4) : 0.0f;
        uint32_t lo6 = 0u, hi6 = 0u, lo4 = 0u, hi4 = 0u;
        float e6 = 0.0f, e4 = 0.0f;
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            uint32_t sg = ((sign >> i) & 1u) << 3;
            uint32_t k6 = st_e2m1_code(a[i] * r6), k4 = st_e2m1_code(a[i] * r4);
            e6 += fabsf(a[i] - st_e2m1_value(k6) * s6);
            e4 += fabsf(a[i] - st_e2m1_value(k4) * s4);
            if (i < 8u) { lo6 |= (k6 | sg) << (4u * i); lo4 |= (k4 | sg) << (4u * i); }
            else { hi6 |= (k6 | sg) << (4u * (i - 8u)); hi4 |= (k4 | sg) << (4u * (i - 8u)); }
        }
        bool use4 = e4 < e6;
        uint32_t lo = use4 ? lo4 : lo6, hi = use4 ? hi4 : hi6;
        uint32_t sc_byte = use4 ? c4 : c6;
        uint32_t s_lane0 = lane & ~3u;
        uint32_t sc0 = __shfl_sync(0xFFFFFFFFu, sc_byte, s_lane0 + 0u);
        uint32_t sc1 = __shfl_sync(0xFFFFFFFFu, sc_byte, s_lane0 + 1u);
        uint32_t sc2 = __shfl_sync(0xFFFFFFFFu, sc_byte, s_lane0 + 2u);
        uint32_t sc3 = __shfl_sync(0xFFFFFFFFu, sc_byte, s_lane0 + 3u);
        if (valid) {
            size_t prow = static_cast<size_t>(p0 + r);
            uint32_t* qw = reinterpret_cast<uint32_t*>(mq) + prow * mq_stride_u32 + (y_tile << 3);
            qw[fp0] = lo;
            qw[fp1] = hi;
            if (sub == 0u) {
                uint32_t sc_pack = sc0 | (sc1 << 8) | (sc2 << 16) | (sc3 << 24);
                reinterpret_cast<uint32_t*>(ms)[prow * ms_stride_u32 + y_tile] = sc_pack;
                mo[prow * n_steps + y_tile] = outer;
            }
        }
    }
}

// Wave 8.2: L2-resident (N_tiles, n_work) grid + per-64-col mo[p0+r, step] + L2::evict_first on W2 weights!
// Grid: (hidden / ST_NVF4_OUTS, n_work, 1), Block: ST_NVF4_THREADS (256), SMEM: 43,520 B.
extern "C" __global__ __launch_bounds__(ST_NVF4_THREADS, 2) void smalltide_moe_w2_nvf4_atomic(
    float* __restrict__ block_out, const uint8_t* __restrict__ mq, const uint8_t* __restrict__ ms, const float* __restrict__ mo,
    const uint8_t* __restrict__ pool, const uint32_t* __restrict__ work, const uint32_t* __restrict__ pairs,
    const uint32_t* __restrict__ route, uint64_t slab_stride, uint32_t hidden, uint32_t inter
) {
    extern __shared__ __align__(16) uint8_t sm_raw[];
    StNvf4Smem& sm = *reinterpret_cast<StNvf4Smem*>(sm_raw);
    uint32_t y_tile = blockIdx.x;
    uint32_t wi = blockIdx.y;
    uint32_t slot = work[wi * 4u], p0 = work[wi * 4u + 1u], np = min(work[wi * 4u + 2u], static_cast<uint32_t>(ST_NVF4_ROWS));
    uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    uint32_t wr = warp / ST_NVF4_WN, wn = warp % ST_NVF4_WN;
    if (np == 0u) return;
    for (uint32_t u = tid; u < ST_NVF4_ROWS; u += ST_NVF4_THREADS) sm.pair[u] = pairs[p0 + min(u, np - 1u)];
    __syncthreads();
    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    size_t wst = inter >> 1, sst = inter >> 4;
    uint32_t n0 = y_tile * ST_NVF4_OUTS;
    float c[4][4][4];
    (void)mo;
    st_nvf4_staged<true, false, true>(c, sm, mq, wst, ms, sst, 0u,
                                      slab + hdr->w2_weight_offset + static_cast<size_t>(n0) * wst, wst,
                                      slab + hdr->w2_scale_offset + static_cast<size_t>(n0) * sst, sst, inter >> 6, np, p0, nullptr);
    float osc = hdr->w2_outer_scale * 0.0625f;

    __syncthreads();
    float* s_out = reinterpret_cast<float*>(sm.ad);
    uint32_t col_drain = tid & 127u;
    uint32_t rb_drain = tid >> 7;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        uint32_t i_lo = wr * 64u + 16u * r + g, i_hi = i_lo + 8u;
        uint32_t sl_lo = wr * 16u + g, sl_hi = sl_lo + 8u;
        bool v_lo = i_lo < np, v_hi = i_hi < np;
        float s_lo = 0.0f, s_hi = 0.0f;
        if (v_lo) {
            uint32_t pr_lo = sm.pair[i_lo];
            s_lo = osc;
            if (route != nullptr) s_lo *= __uint_as_float(route[(pr_lo >> 3) * 16u + 8u + (pr_lo & 7u)]);
        }
        if (v_hi) {
            uint32_t pr_hi = sm.pair[i_hi];
            s_hi = osc;
            if (route != nullptr) s_hi *= __uint_as_float(route[(pr_hi >> 3) * 16u + 8u + (pr_hi & 7u)]);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t n_loc = wn * 32u + 8u * j + 2u * t;
            *reinterpret_cast<float2*>(s_out + sl_lo * 128u + n_loc) = make_float2(c[r][j][0] * s_lo, c[r][j][1] * s_lo);
            *reinterpret_cast<float2*>(s_out + sl_hi * 128u + n_loc) = make_float2(c[r][j][2] * s_hi, c[r][j][3] * s_hi);
        }
        __syncthreads();
        for (uint32_t sr = rb_drain; sr < 32u; sr += 2u) {
            uint32_t i_pair = (sr < 16u) ? (16u * r + sr) : (64u + 16u * r + (sr - 16u));
            if (i_pair < np) {
                uint32_t tok_r = sm.pair[i_pair] >> 3;
                float val = s_out[sr * 128u + col_drain];
                float* dst = block_out + static_cast<size_t>(tok_r) * hidden + n0 + col_drain;
                asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;\n" :: "l"(dst), "f"(val) : "memory");
            }
        }
        if (r < 3) __syncthreads();
    }
}


// Wave 13A.2c: 96-CTA persistent BF16x2 atomic W2 (combines W12C pers + BF16x2!)
extern "C" __global__ __launch_bounds__(ST_NVF4_THREADS, 2) void smalltide_moe_w2_nvf4_atomic_bf16_pers(
    uint16_t* __restrict__ block_out_bf16, const uint8_t* __restrict__ mq, const uint8_t* __restrict__ ms, const float* __restrict__ mo,
    const uint8_t* __restrict__ pool, const uint32_t* __restrict__ work, const uint32_t* __restrict__ pairs,
    const uint32_t* __restrict__ route, uint64_t slab_stride, uint32_t hidden, uint32_t inter
) {
    extern __shared__ __align__(16) uint8_t sm_raw[];
    StNvf4Smem& sm = *reinterpret_cast<StNvf4Smem*>(sm_raw);
    uint32_t* meta = const_cast<uint32_t*>(work) + 4092u;
    const uint32_t tot_nw = meta[0];
    const uint32_t n_tiles = hidden / ST_NVF4_OUTS;
    const uint32_t total_tiles = tot_nw * n_tiles;
    uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    uint32_t wr = warp / ST_NVF4_WN, wn = warp % ST_NVF4_WN;
    __shared__ uint32_t s_tile_id;
    while (true) {
        if (tid == 0u) s_tile_id = atomicAdd(&meta[2], 1u);
        __syncthreads();
        uint32_t tile_id = s_tile_id;
        if (tile_id >= total_tiles) break;
        uint32_t y_tile = tile_id / tot_nw;
        uint32_t wi = tile_id - y_tile * tot_nw;
        uint32_t slot = work[wi * 4u], p0 = work[wi * 4u + 1u], np = min(work[wi * 4u + 2u], static_cast<uint32_t>(ST_NVF4_ROWS));
        if (np == 0u) continue;
        for (uint32_t u = tid; u < ST_NVF4_ROWS; u += ST_NVF4_THREADS) sm.pair[u] = pairs[p0 + min(u, np - 1u)];
        __syncthreads();
        const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
        const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
        size_t wst = inter >> 1, sst = inter >> 4;
        uint32_t n0 = y_tile * ST_NVF4_OUTS;
        float c[4][4][4];
        (void)mo;
        st_nvf4_staged<true, false, true>(c, sm, mq, wst, ms, sst, 0u,
                                          slab + hdr->w2_weight_offset + static_cast<size_t>(n0) * wst, wst,
                                          slab + hdr->w2_scale_offset + static_cast<size_t>(n0) * sst, sst, inter >> 6, np, p0, nullptr);
        float osc = hdr->w2_outer_scale * 0.0625f;
        __syncthreads();
        float* s_out = reinterpret_cast<float*>(sm.ad);
        uint32_t col_pair = tid & 63u;
        uint32_t rb_drain = tid >> 6;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            uint32_t i_lo = wr * 64u + 16u * r + g, i_hi = i_lo + 8u;
            uint32_t sl_lo = wr * 16u + g, sl_hi = sl_lo + 8u;
            bool v_lo = i_lo < np, v_hi = i_hi < np;
            float s_lo = 0.0f, s_hi = 0.0f;
            if (v_lo) {
                uint32_t pr_lo = sm.pair[i_lo];
                s_lo = osc;
                if (route != nullptr) s_lo *= __uint_as_float(route[(pr_lo >> 3) * 16u + 8u + (pr_lo & 7u)]);
            }
            if (v_hi) {
                uint32_t pr_hi = sm.pair[i_hi];
                s_hi = osc;
                if (route != nullptr) s_hi *= __uint_as_float(route[(pr_hi >> 3) * 16u + 8u + (pr_hi & 7u)]);
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t n_loc = wn * 32u + 8u * j + 2u * t;
                *reinterpret_cast<float2*>(s_out + sl_lo * 128u + n_loc) = make_float2(c[r][j][0] * s_lo, c[r][j][1] * s_lo);
                *reinterpret_cast<float2*>(s_out + sl_hi * 128u + n_loc) = make_float2(c[r][j][2] * s_hi, c[r][j][3] * s_hi);
            }
            __syncthreads();
            for (uint32_t sr = rb_drain; sr < 32u; sr += 4u) {
                uint32_t i_pair = (sr < 16u) ? (16u * r + sr) : (64u + 16u * r + (sr - 16u));
                if (i_pair < np) {
                    uint32_t tok_r = sm.pair[i_pair] >> 3;
                    float2 v2 = *reinterpret_cast<const float2*>(s_out + sr * 128u + (col_pair << 1));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
                    __nv_bfloat162 b2 = __floats2bfloat162_rn(v2.x, v2.y);
                    uint32_t pk = *reinterpret_cast<const uint32_t*>(&b2);
                    uint32_t* dst = reinterpret_cast<uint32_t*>(block_out_bf16 + static_cast<size_t>(tok_r) * hidden + n0 + (col_pair << 1));
                    asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;\n" :: "l"(dst), "r"(pk) : "memory");
#else
                    float* dst = reinterpret_cast<float*>(block_out_bf16) + static_cast<size_t>(tok_r) * hidden + n0 + (col_pair << 1);
                    atomicAdd(dst, v2.x);
                    atomicAdd(dst + 1, v2.y);
#endif
                }
            }
            __syncthreads();
        }
    }
}


extern "C" __global__ __launch_bounds__(ST_NVF4_THREADS, 2) void smalltide_moe_w13_nvf4_contig_pers(
    uint8_t* __restrict__ mq, uint8_t* __restrict__ ms, float* __restrict__ mo,
    const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, const float* __restrict__ xo,
    const uint8_t* __restrict__ pool, const uint32_t* __restrict__ work, const uint32_t* __restrict__ pairs,
    uint64_t slab_stride, uint32_t hidden, uint32_t inter, float gate_cap, float up_cap
) {
    extern __shared__ __align__(16) uint8_t sm_raw[];
    StNvf4Smem& sm = *reinterpret_cast<StNvf4Smem*>(sm_raw);
    uint32_t* meta = const_cast<uint32_t*>(work) + 4092u;
    const uint32_t tot_nw = meta[0];
    const uint32_t n_tiles = (2u * inter) / ST_NVF4_OUTS;
    const uint32_t total_tiles = tot_nw * n_tiles;
    uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    uint32_t wr = warp / ST_NVF4_WN, wn = warp % ST_NVF4_WN;
    __shared__ uint32_t s_tile_id;
    while (true) {
        if (tid == 0u) s_tile_id = atomicAdd(&meta[1], 1u);
        __syncthreads();
        uint32_t tile_id = s_tile_id;
        if (tile_id >= total_tiles) break;
        uint32_t y_tile = tile_id / tot_nw;
        uint32_t wi = tile_id - y_tile * tot_nw;
        uint32_t slot = work[wi * 4u], p0 = work[wi * 4u + 1u], np = min(work[wi * 4u + 2u], static_cast<uint32_t>(ST_NVF4_ROWS));
        if (np == 0u) continue;
        for (uint32_t u = tid; u < ST_NVF4_ROWS; u += ST_NVF4_THREADS) sm.pair[u] = pairs[p0 + min(u, np - 1u)];
        __syncthreads();
        const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
        const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
        size_t wst = hidden >> 1, sst = hidden >> 4;
        uint32_t n0 = y_tile * ST_NVF4_OUTS;
        float c[4][4][4];
        st_nvf4_staged<false, false, true>(c, sm, xq, wst, xs, sst, 3u,
                                           slab + hdr->w13_weight_offset + static_cast<size_t>(n0) * wst, wst,
                                           slab + hdr->w13_scale_offset + static_cast<size_t>(n0) * sst, sst, hidden >> 6, np);
        float osc = hdr->w13_outer_scale, osc_u = slab_w3_outer(hdr);
        float gc = slab_plain_swiglu(hdr) ? 0.0f : gate_cap, uc = slab_plain_swiglu(hdr) ? 0.0f : up_cap;
        __syncthreads();
        float* s_mid_f = reinterpret_cast<float*>(sm.ad);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            uint32_t i_lo = wr * 64u + 16u * r + g, i_hi = i_lo + 8u;
            if (i_lo - g >= np) break;
            bool v_lo = i_lo < np, v_hi = i_hi < np;
            float s_lo = v_lo ? (osc * xo[sm.pair[i_lo] >> 3]) : 0.0f;
            float s_hi = v_hi ? (osc * xo[sm.pair[i_hi] >> 3]) : 0.0f;
            float su_lo = v_lo ? (osc_u * xo[sm.pair[i_lo] >> 3]) : 0.0f;
            float su_hi = v_hi ? (osc_u * xo[sm.pair[i_hi] >> 3]) : 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t rr_loc = wn * 16u + 4u * j + t;
                uint32_t c_lo = wr * 64u + 16u * r + g, c_hi = c_lo + 8u;
                float gt_lo = c[r][j][0] * s_lo, up_lo = c[r][j][1] * su_lo;
                float gt_hi = c[r][j][2] * s_hi, up_hi = c[r][j][3] * su_hi;
                if (gc > 0.0f) gt_lo = fminf(gt_lo, gc);
                if (uc > 0.0f) up_lo = fminf(fmaxf(up_lo, -uc), uc);
                if (gc > 0.0f) gt_hi = fminf(gt_hi, gc);
                if (uc > 0.0f) up_hi = fminf(fmaxf(up_hi, -uc), uc);
                float sl_lo = gt_lo / (1.0f + __expf(-gt_lo));
                float sl_hi = gt_hi / (1.0f + __expf(-gt_hi));
                s_mid_f[c_lo * 64u + rr_loc] = sl_lo * up_lo;
                s_mid_f[c_hi * 64u + rr_loc] = sl_hi * up_hi;
            }
        }
        __syncthreads();
        uint32_t mq_stride_u32 = inter >> 3, ms_stride_u32 = inter >> 6, n_steps = inter >> 6;
        uint32_t sub = tid & 3u, r_local = tid >> 2;
        constexpr float outer = 0.0625f, inv_outer = 16.0f;
        for (uint32_t r = r_local; r < np; r += 64u) {
            uint32_t base = r * 64u + sub * 16u;
            float a[16]; uint32_t sign = 0u; float bmax = 0.0f;
            #pragma unroll
            for (uint32_t k = 0u; k < 16u; ++k) {
                float v = s_mid_f[base + k];
                if (signbit(v)) sign |= 1u << k;
                a[k] = fabsf(v);
                bmax = fmaxf(bmax, a[k]);
            }
            uint32_t c6 = st_e4m3_encode_pos(bmax * (1.0f / 6.0f) * inv_outer);
            uint32_t c4 = st_e4m3_encode_pos(bmax * 0.25f * inv_outer);
            float s6 = st_e4m3_decode_pos(c6) * outer, s4 = st_e4m3_decode_pos(c4) * outer;
            float r6 = s6 > 0.0f ? 1.0f / s6 : 0.0f, r4 = s4 > 0.0f ? 1.0f / s4 : 0.0f;
            uint32_t lo6 = 0u, hi6 = 0u, lo4 = 0u, hi4 = 0u; float e6 = 0.0f, e4 = 0.0f;
            #pragma unroll
            for (uint32_t k = 0u; k < 16u; ++k) {
                uint32_t sg = ((sign >> k) & 1u) << 3;
                uint32_t k6 = st_e2m1_code(a[k] * r6), k4 = st_e2m1_code(a[k] * r4);
                e6 += fabsf(a[k] - st_e2m1_value(k6) * s6); e4 += fabsf(a[k] - st_e2m1_value(k4) * s4);
                if (k < 8u) { lo6 |= (k6 | sg) << (4u * k); lo4 |= (k4 | sg) << (4u * k); }
                else { hi6 |= (k6 | sg) << (4u * (k - 8u)); hi4 |= (k4 | sg) << (4u * (k - 8u)); }
            }
            bool use4 = e4 < e6;
            uint32_t lo = use4 ? lo4 : lo6, hi = use4 ? hi4 : hi6;
            uint32_t j0 = sub << 1, j1 = j0 + 1u;
            uint32_t fp0 = j0 < 4u ? (j0 << 1) : (((j0 - 4u) << 1) | 1u);
            uint32_t fp1 = j1 < 4u ? (j1 << 1) : (((j1 - 4u) << 1) | 1u);
            uint32_t sc_byte = use4 ? c4 : c6;
            uint32_t s_lane0 = (tid & 31u) & ~3u;
            uint32_t sc0 = __shfl_sync(0xFFFFFFFFu, sc_byte, s_lane0 + 0u);
            uint32_t sc1 = __shfl_sync(0xFFFFFFFFu, sc_byte, s_lane0 + 1u);
            uint32_t sc2 = __shfl_sync(0xFFFFFFFFu, sc_byte, s_lane0 + 2u);
            uint32_t sc3 = __shfl_sync(0xFFFFFFFFu, sc_byte, s_lane0 + 3u);
            size_t prow = static_cast<size_t>(p0 + r);
            uint32_t* qw = reinterpret_cast<uint32_t*>(mq) + prow * mq_stride_u32 + (y_tile << 3);
            qw[fp0] = lo; qw[fp1] = hi;
            if (sub == 0u) {
                reinterpret_cast<uint32_t*>(ms)[prow * ms_stride_u32 + y_tile] = sc0 | (sc1 << 8) | (sc2 << 16) | (sc3 << 24);
                mo[prow * n_steps + y_tile] = outer;
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(ST_NVF4_THREADS, 2) void smalltide_moe_w2_nvf4_atomic_pers(
    float* __restrict__ block_out, const uint8_t* __restrict__ mq, const uint8_t* __restrict__ ms, const float* __restrict__ mo,
    const uint8_t* __restrict__ pool, const uint32_t* __restrict__ work, const uint32_t* __restrict__ pairs,
    const uint32_t* __restrict__ route, uint64_t slab_stride, uint32_t hidden, uint32_t inter
) {
    extern __shared__ __align__(16) uint8_t sm_raw[];
    StNvf4Smem& sm = *reinterpret_cast<StNvf4Smem*>(sm_raw);
    uint32_t* meta = const_cast<uint32_t*>(work) + 4092u;
    const uint32_t tot_nw = meta[0];
    const uint32_t n_tiles = hidden / ST_NVF4_OUTS;
    const uint32_t total_tiles = tot_nw * n_tiles;
    uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    uint32_t wr = warp / ST_NVF4_WN, wn = warp % ST_NVF4_WN;
    __shared__ uint32_t s_tile_id;
    while (true) {
        if (tid == 0u) s_tile_id = atomicAdd(&meta[2], 1u);
        __syncthreads();
        uint32_t tile_id = s_tile_id;
        if (tile_id >= total_tiles) break;
        uint32_t y_tile = tile_id / tot_nw;
        uint32_t wi = tile_id - y_tile * tot_nw;
        uint32_t slot = work[wi * 4u], p0 = work[wi * 4u + 1u], np = min(work[wi * 4u + 2u], static_cast<uint32_t>(ST_NVF4_ROWS));
        if (np == 0u) continue;
        for (uint32_t u = tid; u < ST_NVF4_ROWS; u += ST_NVF4_THREADS) sm.pair[u] = pairs[p0 + min(u, np - 1u)];
        __syncthreads();
        const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
        const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
        size_t wst = inter >> 1, sst = inter >> 4;
        uint32_t n0 = y_tile * ST_NVF4_OUTS;
        float c[4][4][4];
        (void)mo;
        st_nvf4_staged<true, false, true>(c, sm, mq, wst, ms, sst, 0u,
                                          slab + hdr->w2_weight_offset + static_cast<size_t>(n0) * wst, wst,
                                          slab + hdr->w2_scale_offset + static_cast<size_t>(n0) * sst, sst, inter >> 6, np, p0, nullptr);
        float osc = hdr->w2_outer_scale * 0.0625f;
        __syncthreads();
        float* s_out = reinterpret_cast<float*>(sm.ad);
        uint32_t col_drain = tid & 127u, rb_drain = tid >> 7;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            uint32_t i_lo = wr * 64u + 16u * r + g, i_hi = i_lo + 8u;
            uint32_t sl_lo = wr * 16u + g, sl_hi = sl_lo + 8u;
            bool v_lo = i_lo < np, v_hi = i_hi < np;
            float s_lo = 0.0f, s_hi = 0.0f;
            if (v_lo) { uint32_t pr_lo = sm.pair[i_lo]; s_lo = osc; if (route != nullptr) s_lo *= __uint_as_float(route[(pr_lo >> 3) * 16u + 8u + (pr_lo & 7u)]); }
            if (v_hi) { uint32_t pr_hi = sm.pair[i_hi]; s_hi = osc; if (route != nullptr) s_hi *= __uint_as_float(route[(pr_hi >> 3) * 16u + 8u + (pr_hi & 7u)]); }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t n_loc = wn * 32u + 8u * j + 2u * t;
                *reinterpret_cast<float2*>(s_out + sl_lo * 128u + n_loc) = make_float2(c[r][j][0] * s_lo, c[r][j][1] * s_lo);
                *reinterpret_cast<float2*>(s_out + sl_hi * 128u + n_loc) = make_float2(c[r][j][2] * s_hi, c[r][j][3] * s_hi);
            }
            __syncthreads();
            for (uint32_t sr = rb_drain; sr < 32u; sr += 2u) {
                uint32_t i_pair = (sr < 16u) ? (16u * r + sr) : (64u + 16u * r + (sr - 16u));
                if (i_pair < np) {
                    uint32_t tok_r = sm.pair[i_pair] >> 3;
                    float val = s_out[sr * 128u + col_drain];
                    float* dst = block_out + static_cast<size_t>(tok_r) * hidden + n0 + col_drain;
                    asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;\n" :: "l"(dst), "f"(val) : "memory");
                }
            }
            __syncthreads();
        }
    }
}

// Wave 12C.3: BF16x2 atomic W2 (16.8 MB L2-resident block_out!)
extern "C" __global__ __launch_bounds__(ST_NVF4_THREADS, 2) void smalltide_moe_w2_nvf4_atomic_bf16(
    uint16_t* __restrict__ block_out_bf16, const uint8_t* __restrict__ mq, const uint8_t* __restrict__ ms, const float* __restrict__ mo,
    const uint8_t* __restrict__ pool, const uint32_t* __restrict__ work, const uint32_t* __restrict__ pairs,
    const uint32_t* __restrict__ route, uint64_t slab_stride, uint32_t hidden, uint32_t inter
) {
    extern __shared__ __align__(16) uint8_t sm_raw[];
    StNvf4Smem& sm = *reinterpret_cast<StNvf4Smem*>(sm_raw);
    const uint32_t n_work = gridDim.x;
    uint32_t wi = blockIdx.x;
    uint32_t y_tile = blockIdx.y;
    if (n_work > 300u) {
        constexpr uint32_t WI_GRP = 32u;
        constexpr uint32_t Y_GRP = 2u;
        const uint32_t linear = blockIdx.y * n_work + blockIdx.x;
        const uint32_t pass_tiles = n_work * Y_GRP;
        const uint32_t y_pass = linear / pass_tiles;
        const uint32_t rem = linear - y_pass * pass_tiles;
        const uint32_t wg_idx = rem / (WI_GRP * Y_GRP);
        const uint32_t in_grp = rem - wg_idx * (WI_GRP * Y_GRP);
        const uint32_t wi_base = wg_idx * WI_GRP;
        const uint32_t wg_len = min(WI_GRP, n_work - wi_base);
        wi = wi_base + (in_grp % wg_len);
        y_tile = y_pass * Y_GRP + (in_grp / wg_len);
    }
    uint32_t slot = work[wi * 4u], p0 = work[wi * 4u + 1u], np = min(work[wi * 4u + 2u], static_cast<uint32_t>(ST_NVF4_ROWS));
    uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    uint32_t wr = warp / ST_NVF4_WN, wn = warp % ST_NVF4_WN;
    if (np == 0u) return;
    for (uint32_t u = tid; u < ST_NVF4_ROWS; u += ST_NVF4_THREADS) sm.pair[u] = pairs[p0 + min(u, np - 1u)];
    __syncthreads();
    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    size_t wst = inter >> 1, sst = inter >> 4;
    uint32_t n0 = y_tile * ST_NVF4_OUTS;
    float c[4][4][4];
    (void)mo;
    st_nvf4_staged<true, false, true>(c, sm, mq, wst, ms, sst, 0u,
                                      slab + hdr->w2_weight_offset + static_cast<size_t>(n0) * wst, wst,
                                      slab + hdr->w2_scale_offset + static_cast<size_t>(n0) * sst, sst, inter >> 6, np, p0, nullptr);
    float osc = hdr->w2_outer_scale * 0.0625f;

    __syncthreads();
    float* s_out = reinterpret_cast<float*>(sm.ad);
    uint32_t col_pair = tid & 63u;
    uint32_t rb_drain = tid >> 6;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        uint32_t i_lo = wr * 64u + 16u * r + g, i_hi = i_lo + 8u;
        uint32_t sl_lo = wr * 16u + g, sl_hi = sl_lo + 8u;
        bool v_lo = i_lo < np, v_hi = i_hi < np;
        float s_lo = 0.0f, s_hi = 0.0f;
        if (v_lo) { uint32_t pr_lo = sm.pair[i_lo]; s_lo = osc; if (route != nullptr) s_lo *= __uint_as_float(route[(pr_lo >> 3) * 16u + 8u + (pr_lo & 7u)]); }
        if (v_hi) { uint32_t pr_hi = sm.pair[i_hi]; s_hi = osc; if (route != nullptr) s_hi *= __uint_as_float(route[(pr_hi >> 3) * 16u + 8u + (pr_hi & 7u)]); }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t n_loc = wn * 32u + 8u * j + 2u * t;
            *reinterpret_cast<float2*>(s_out + sl_lo * 128u + n_loc) = make_float2(c[r][j][0] * s_lo, c[r][j][1] * s_lo);
            *reinterpret_cast<float2*>(s_out + sl_hi * 128u + n_loc) = make_float2(c[r][j][2] * s_hi, c[r][j][3] * s_hi);
        }
        __syncthreads();
        for (uint32_t sr = rb_drain; sr < 32u; sr += 4u) {
            uint32_t i_pair = (sr < 16u) ? (16u * r + sr) : (64u + 16u * r + (sr - 16u));
            if (i_pair < np) {
                uint32_t tok_r = sm.pair[i_pair] >> 3;
                float2 v2 = *reinterpret_cast<const float2*>(s_out + sr * 128u + (col_pair << 1));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
                __nv_bfloat162 b2 = __floats2bfloat162_rn(v2.x, v2.y);
                uint32_t pk = *reinterpret_cast<const uint32_t*>(&b2);
                uint32_t* dst = reinterpret_cast<uint32_t*>(block_out_bf16 + static_cast<size_t>(tok_r) * hidden + n0 + (col_pair << 1));
                asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;\n" :: "l"(dst), "r"(pk) : "memory");
#else
                atomicAdd(reinterpret_cast<__nv_bfloat16*>(block_out_bf16 + static_cast<size_t>(tok_r) * hidden + n0 + (col_pair << 1)), __float2bfloat16(v2.x));
                atomicAdd(reinterpret_cast<__nv_bfloat16*>(block_out_bf16 + static_cast<size_t>(tok_r) * hidden + n0 + (col_pair << 1) + 1u), __float2bfloat16(v2.y));
#endif
            }
        }
        if (r < 3) __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(ST_NVF4_THREADS, 2) void smalltide_moe_w2_nvf4_atomic_s32(
    int32_t* __restrict__ block_out_s32, const uint8_t* __restrict__ mq, const uint8_t* __restrict__ ms, const float* __restrict__ mo,
    const uint8_t* __restrict__ pool, const uint32_t* __restrict__ work, const uint32_t* __restrict__ pairs,
    const uint32_t* __restrict__ route, uint64_t slab_stride, uint32_t hidden, uint32_t inter
) {
    extern __shared__ __align__(16) uint8_t sm_raw[];
    StNvf4Smem& sm = *reinterpret_cast<StNvf4Smem*>(sm_raw);
    const uint32_t n_work = gridDim.x;
    uint32_t wi = blockIdx.x;
    uint32_t y_tile = blockIdx.y;
    if (n_work > 300u) {
        // Wave 20A.2: Y_GRP=1 keeps active s32 strip at 4 MiB (@8K) / 2 MiB (@4K) -> -193 us/layer in GB10 L2!
        constexpr uint32_t WI_GRP = 32u;
        constexpr uint32_t Y_GRP = 1u;
        const uint32_t linear = blockIdx.y * n_work + blockIdx.x;
        const uint32_t pass_tiles = n_work * Y_GRP;
        const uint32_t y_pass = linear / pass_tiles;
        const uint32_t rem = linear - y_pass * pass_tiles;
        const uint32_t wg_idx = rem / (WI_GRP * Y_GRP);
        const uint32_t in_grp = rem - wg_idx * (WI_GRP * Y_GRP);
        const uint32_t wi_base = wg_idx * WI_GRP;
        const uint32_t wg_len = min(WI_GRP, n_work - wi_base);
        wi = wi_base + (in_grp % wg_len);
        y_tile = y_pass * Y_GRP + (in_grp / wg_len);
    }
    uint32_t slot = work[wi * 4u], p0 = work[wi * 4u + 1u], np = min(work[wi * 4u + 2u], static_cast<uint32_t>(ST_NVF4_ROWS));
    uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    uint32_t wr = warp / ST_NVF4_WN, wn = warp % ST_NVF4_WN;
    if (np == 0u) return;
    for (uint32_t u = tid; u < ST_NVF4_ROWS; u += ST_NVF4_THREADS) sm.pair[u] = pairs[p0 + min(u, np - 1u)];
    __syncthreads();
    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    size_t wst = inter >> 1, sst = inter >> 4;
    uint32_t n0 = y_tile * ST_NVF4_OUTS;
    float c[4][4][4];
    (void)mo;
    st_nvf4_staged<true, false, true>(c, sm, mq, wst, ms, sst, 0u,
                                      slab + hdr->w2_weight_offset + static_cast<size_t>(n0) * wst, wst,
                                      slab + hdr->w2_scale_offset + static_cast<size_t>(n0) * sst, sst, inter >> 6, np, p0, nullptr);
    float osc = hdr->w2_outer_scale * 2048.0f;

    __syncthreads();
    float* s_out = reinterpret_cast<float*>(sm.ad);
    uint32_t col_drain = tid & 127u;
    uint32_t rb_drain = tid >> 7;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        uint32_t i_lo = wr * 64u + 16u * r + g, i_hi = i_lo + 8u;
        uint32_t sl_lo = wr * 16u + g, sl_hi = sl_lo + 8u;
        bool v_lo = i_lo < np, v_hi = i_hi < np;
        float s_lo = 0.0f, s_hi = 0.0f;
        if (v_lo) { uint32_t pr_lo = sm.pair[i_lo]; s_lo = osc; if (route != nullptr) s_lo *= __uint_as_float(route[(pr_lo >> 3) * 16u + 8u + (pr_lo & 7u)]); }
        if (v_hi) { uint32_t pr_hi = sm.pair[i_hi]; s_hi = osc; if (route != nullptr) s_hi *= __uint_as_float(route[(pr_hi >> 3) * 16u + 8u + (pr_hi & 7u)]); }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t n_loc = wn * 32u + 8u * j + 2u * t;
            *reinterpret_cast<float2*>(s_out + sl_lo * 128u + n_loc) = make_float2(c[r][j][0] * s_lo, c[r][j][1] * s_lo);
            *reinterpret_cast<float2*>(s_out + sl_hi * 128u + n_loc) = make_float2(c[r][j][2] * s_hi, c[r][j][3] * s_hi);
        }
        __syncthreads();
        for (uint32_t sr = rb_drain; sr < 32u; sr += 2u) {
            uint32_t i_pair = (sr < 16u) ? (16u * r + sr) : (64u + 16u * r + (sr - 16u));
            if (i_pair < np) {
                uint32_t tok_r = sm.pair[i_pair] >> 3;
                float val = s_out[sr * 128u + col_drain];
                val = fminf(fmaxf(val, -200000000.0f), 200000000.0f);
                int32_t qv = __float2int_rn(val);
                int32_t* dst = block_out_s32 + static_cast<size_t>(tok_r) * hidden + n0 + col_drain;
                asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n" :: "l"(dst), "r"(qv) : "memory");
            }
        }
        if (r < 3) __syncthreads();
    }
}

// Wave 20A.2: L2-resident strip-sliced deterministic int32 atomic W2 (S = 2^15 = 32768.0f).
// Writes ONLY into `s32_hot[rows, strip_cols]` (4 MiB @ 8K for 1 strip = 128 cols), staying 100% L2-resident
// on GB10 24 MiB L2 alongside `mq+ms` (18 MiB), then drained+added to shared+zeroed to BF16 by
// `smalltide_qwen4_s32_hot_to_bf16_add_shared_zero`.
// Grid: (n_work, y_tiles_per_pass, 1), Block: ST_NVF4_THREADS (256).
extern "C" __global__ __launch_bounds__(ST_NVF4_THREADS, 2) void smalltide_moe_w2_nvf4_atomic_s32_strip(
    int32_t* __restrict__ s32_hot, const uint8_t* __restrict__ mq, const uint8_t* __restrict__ ms, const float* __restrict__ mo,
    const uint8_t* __restrict__ pool, const uint32_t* __restrict__ work, const uint32_t* __restrict__ pairs,
    const uint32_t* __restrict__ route, uint64_t slab_stride, uint32_t hidden, uint32_t inter,
    uint32_t y_tile_base, uint32_t strip_cols
) {
    extern __shared__ __align__(16) uint8_t sm_raw[];
    StNvf4Smem& sm = *reinterpret_cast<StNvf4Smem*>(sm_raw);
    uint32_t wi = blockIdx.x;
    uint32_t y_slot = blockIdx.y;
    uint32_t y_tile = y_tile_base + y_slot;
    uint32_t slot = work[wi * 4u], p0 = work[wi * 4u + 1u], np = min(work[wi * 4u + 2u], static_cast<uint32_t>(ST_NVF4_ROWS));
    uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    uint32_t wr = warp / ST_NVF4_WN, wn = warp % ST_NVF4_WN;
    if (np == 0u) return;
    for (uint32_t u = tid; u < ST_NVF4_ROWS; u += ST_NVF4_THREADS) sm.pair[u] = pairs[p0 + min(u, np - 1u)];
    __syncthreads();
    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    size_t wst = inter >> 1, sst = inter >> 4;
    uint32_t n0 = y_tile * ST_NVF4_OUTS;
    uint32_t local_n0 = y_slot * ST_NVF4_OUTS;
    float c[4][4][4];
    (void)mo;
    (void)hidden;
    st_nvf4_staged<true, false, true>(c, sm, mq, wst, ms, sst, 0u,
                                      slab + hdr->w2_weight_offset + static_cast<size_t>(n0) * wst, wst,
                                      slab + hdr->w2_scale_offset + static_cast<size_t>(n0) * sst, sst, inter >> 6, np, p0, nullptr);
    float osc = hdr->w2_outer_scale * 2048.0f;

    __syncthreads();
    float* s_out = reinterpret_cast<float*>(sm.ad);
    uint32_t col_drain = tid & 127u;
    uint32_t rb_drain = tid >> 7;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        uint32_t i_lo = wr * 64u + 16u * r + g, i_hi = i_lo + 8u;
        uint32_t sl_lo = wr * 16u + g, sl_hi = sl_lo + 8u;
        bool v_lo = i_lo < np, v_hi = i_hi < np;
        float s_lo = 0.0f, s_hi = 0.0f;
        if (v_lo) {
            uint32_t pr_lo = sm.pair[i_lo];
            s_lo = osc;
            if (route != nullptr) s_lo *= __uint_as_float(route[(pr_lo >> 3) * 16u + 8u + (pr_lo & 7u)]);
        }
        if (v_hi) {
            uint32_t pr_hi = sm.pair[i_hi];
            s_hi = osc;
            if (route != nullptr) s_hi *= __uint_as_float(route[(pr_hi >> 3) * 16u + 8u + (pr_hi & 7u)]);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t n_loc = wn * 32u + 8u * j + 2u * t;
            *reinterpret_cast<float2*>(s_out + sl_lo * 128u + n_loc) = make_float2(c[r][j][0] * s_lo, c[r][j][1] * s_lo);
            *reinterpret_cast<float2*>(s_out + sl_hi * 128u + n_loc) = make_float2(c[r][j][2] * s_hi, c[r][j][3] * s_hi);
        }
        __syncthreads();
        for (uint32_t sr = rb_drain; sr < 32u; sr += 2u) {
            uint32_t i_pair = (sr < 16u) ? (16u * r + sr) : (64u + 16u * r + (sr - 16u));
            if (i_pair < np) {
                uint32_t tok_r = sm.pair[i_pair] >> 3;
                float val = s_out[sr * 128u + col_drain];
                val = fminf(fmaxf(val, -200000000.0f), 200000000.0f);
                int32_t qv = __float2int_rn(val);
                int32_t* dst = s32_hot + static_cast<size_t>(tok_r) * strip_cols + local_n0 + col_drain;
                asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n" :: "l"(dst), "r"(qv) : "memory");
            }
        }
        if (r < 3) __syncthreads();
    }
}


struct StNvf4M32W13Smem {
    uint8_t ad[2][32 * 32];   // 2048 B: 32 pairs x 32B/step x 2 stages
    uint8_t bd[2][64 * 32];   // 4096 B: 64 outs  x 32B/step x 2 stages
    uint32_t as[2][32];       //  256 B: 32 pairs x 4B/step  x 2 stages
    uint32_t bs[2][64];       //  512 B: 64 outs  x 4B/step  x 2 stages
    uint32_t pair[32];        //  128 B
};

struct StNvf4M32W2Smem {
    uint8_t ad[2][32 * 32];   // 2048 B: 32 pairs x 32B/step x 2 stages
    uint8_t bd[2][128 * 32];  // 8192 B: 128 outs x 32B/step x 2 stages (also reused as float s_out[16][128])
    uint32_t as[2][32];       //  256 B: 32 pairs x 4B/step  x 2 stages
    uint32_t bs[2][128];      // 1024 B: 128 outs x 4B/step  x 2 stages
    uint32_t pair[32];        //  128 B
};


extern "C" __global__ __launch_bounds__(128, 4) void smalltide_qwen4_moe_w13_nvf4_grouped_m32(
    uint8_t* __restrict__ mq,
    uint8_t* __restrict__ ms,
    float* __restrict__ mo,
    const uint8_t* __restrict__ xq,
    const uint8_t* __restrict__ xs,
    const float* __restrict__ xo,
    const uint8_t* __restrict__ pool,
    const uint32_t* __restrict__ work,
    const uint32_t* __restrict__ pairs,
    uint64_t slab_stride,
    uint32_t hidden,
    uint32_t inter,
    float gate_cap,
    float up_cap
) {
    __shared__ __align__(16) StNvf4M32W13Smem sm;
    const uint32_t wi = blockIdx.x;
    const uint32_t y_tile = blockIdx.y; // 0..15 -> 64 gate/up rows -> 32 SiTU cols
    const uint32_t np = min(work[wi * 4u + 2u], 32u);
    if (np == 0u) return;
    const uint32_t slot = work[wi * 4u + 0u];
    const uint32_t p0 = work[wi * 4u + 1u];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;

    if (tid < 32u) {
        sm.pair[tid] = pairs[p0 + min(tid, np - 1u)];
    }
    __syncthreads();

    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const size_t wst = hidden >> 1; // 1024 B
    const size_t sst = hidden >> 4; //  128 B
    const uint32_t n0 = y_tile * 64u;
    const uint8_t* w_base = slab + hdr->w13_weight_offset + static_cast<size_t>(n0) * wst;
    const uint8_t* s_base = slab + hdr->w13_scale_offset + static_cast<size_t>(n0) * sst;
    const uint32_t n_steps = hidden >> 6; // 32
    const uint32_t rows_used = (np + 15u) & ~15u; // 16 or 32
    const bool has_r1 = (np > 16u);

    auto stage = [&](uint32_t st) {
        const uint32_t b = st & 1u;
        // A: 32 rows x 32B = 64 x 16B loads (tid < 64)
        if (tid < 64u) {
            uint32_t row = tid >> 1;
            uint32_t part = (tid & 1u) << 4;
            if (row < rows_used) {
                uint32_t a_idx = sm.pair[row] >> 3;
                st_cp_async16(&sm.ad[b][row * 32u + part], xq + static_cast<size_t>(a_idx) * wst + st * 32u + part);
            }
        }
        // B: 64 outs x 32B = 128 x 16B loads (all 128 threads)
        {
            uint32_t out = tid >> 1;
            uint32_t part = (tid & 1u) << 4;
            st_cp_async16(&sm.bd[b][out * 32u + part], w_base + static_cast<size_t>(out) * wst + st * 32u + part);
        }
        // Scales: A (32 u32), B (64 u32)
        if (tid < 32u) {
            if (tid < rows_used) {
                uint32_t a_idx = sm.pair[tid] >> 3;
                st_cp_async4(&sm.as[b][tid], xs + static_cast<size_t>(a_idx) * sst + st * 4u);
            }
        } else if (tid < 96u) {
            uint32_t out = tid - 32u;
            st_cp_async4(&sm.bs[b][out], s_base + static_cast<size_t>(out) * sst + st * 4u);
        }
        st_cp_async_commit();
    };

    float c0[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    float c1[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

    stage(0u);
    for (uint32_t st = 0u; st < n_steps; ++st) {
        const uint32_t b = st & 1u;
        st_cp_async_wait((st + 1u < n_steps) ? 0u : 0u);
        __syncthreads();
        if (st + 1u < n_steps) stage(st + 1u);

        uint32_t b0[2], b1[2], sb[2];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            uint32_t out = warp * 16u + j * 8u + g;
            const uint32_t* wd = reinterpret_cast<const uint32_t*>(&sm.bd[b][out * 32u]);
            b0[j] = wd[t];
            b1[j] = wd[4u + t];
            sb[j] = sm.bs[b][out];
        }
        {
            const uint32_t row_lo = g, row_hi = g + 8u;
            const unsigned long long lo = reinterpret_cast<const unsigned long long*>(&sm.ad[b][row_lo * 32u])[t];
            const unsigned long long hi = reinterpret_cast<const unsigned long long*>(&sm.ad[b][row_hi * 32u])[t];
            const uint32_t sa = sm.as[b][(t == 1u) ? row_hi : row_lo];
            const uint32_t a0 = static_cast<uint32_t>(lo), a2 = static_cast<uint32_t>(lo >> 32);
            const uint32_t a1 = static_cast<uint32_t>(hi), a3 = static_cast<uint32_t>(hi >> 32);
            st_mma_nvf4(c0[0], a0, a1, a2, a3, b0[0], b1[0], sa, sb[0]);
            st_mma_nvf4(c0[1], a0, a1, a2, a3, b0[1], b1[1], sa, sb[1]);
        }
        if (has_r1) {
            const uint32_t row_lo = 16u + g, row_hi = 24u + g;
            const unsigned long long lo = reinterpret_cast<const unsigned long long*>(&sm.ad[b][row_lo * 32u])[t];
            const unsigned long long hi = reinterpret_cast<const unsigned long long*>(&sm.ad[b][row_hi * 32u])[t];
            const uint32_t sa = sm.as[b][(t == 1u) ? row_hi : row_lo];
            const uint32_t a0 = static_cast<uint32_t>(lo), a2 = static_cast<uint32_t>(lo >> 32);
            const uint32_t a1 = static_cast<uint32_t>(hi), a3 = static_cast<uint32_t>(hi >> 32);
            st_mma_nvf4(c1[0], a0, a1, a2, a3, b0[0], b1[0], sa, sb[0]);
            st_mma_nvf4(c1[1], a0, a1, a2, a3, b0[1], b1[1], sa, sb[1]);
        }
    }

    const float osc = hdr->w13_outer_scale;
    const float osc_u = slab_w3_outer(hdr);
    const float gc = slab_plain_swiglu(hdr) ? 0.0f : gate_cap;
    const float uc = slab_plain_swiglu(hdr) ? 0.0f : up_cap;

    // Reuse sm.ad + sm.bd (6144 B >= 32 * 32 * 4 = 4096 B) for FP32 SiTU values.
    __syncthreads();
    float* s_mid_f = reinterpret_cast<float*>(sm.ad);
    auto write_group = [&](uint32_t r_base, const float (&cg)[2][4]) {
        uint32_t i_lo = r_base + g, i_hi = i_lo + 8u;
        bool v_lo = (i_lo < np), v_hi = (i_hi < np);
        float x_lo = v_lo ? xo[sm.pair[i_lo] >> 3] : 0.0f;
        float x_hi = v_hi ? xo[sm.pair[i_hi] >> 3] : 0.0f;
        float s_lo = osc * x_lo, su_lo = osc_u * x_lo;
        float s_hi = osc * x_hi, su_hi = osc_u * x_hi;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            uint32_t rr_loc = warp * 8u + 4u * j + t;
            if (v_lo) s_mid_f[i_lo * 32u + rr_loc] = situ_f32(cg[j][0] * s_lo, cg[j][1] * su_lo, gc, uc);
            if (v_hi) s_mid_f[i_hi * 32u + rr_loc] = situ_f32(cg[j][2] * s_hi, cg[j][3] * su_hi, gc, uc);
        }
    };
    write_group(0u, c0);
    if (has_r1) write_group(16u, c1);
    __syncthreads();

    // Direct 32-col NVFP4 quant (2 threads/row x 32 rows = 64 threads; fixed outer=1/16).
    if (tid < 64u) {
        const uint32_t r = tid >> 1;
        const uint32_t sub = tid & 1u;
        if (r < np) {
            const float4* sp4 = reinterpret_cast<const float4*>(s_mid_f + r * 32u) + (sub << 2);
            float4 v0 = sp4[0], v1 = sp4[1], v2 = sp4[2], v3 = sp4[3];
            float sv[16] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
                            v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w};
            float a[16];
            float bmax = 0.0f;
            uint32_t sign = 0u;
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                a[i] = fabsf(sv[i]);
                bmax = fmaxf(bmax, a[i]);
                sign |= (__float_as_uint(sv[i]) >> 31) << i;
            }
            constexpr float outer = 0.0625f;
            constexpr float inv_outer = 16.0f;
            uint32_t c6 = st_e4m3_encode_pos(bmax * (1.0f / 6.0f) * inv_outer);
            uint32_t c4 = st_e4m3_encode_pos(bmax * 0.25f * inv_outer);
            float s6 = st_e4m3_decode_pos(c6) * outer, s4 = st_e4m3_decode_pos(c4) * outer;
            float r6 = (s6 > 0.0f) ? (1.0f / s6) : 0.0f, r4 = (s4 > 0.0f) ? (1.0f / s4) : 0.0f;
            uint32_t lo6 = 0u, hi6 = 0u, lo4 = 0u, hi4 = 0u;
            float e6 = 0.0f, e4 = 0.0f;
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                uint32_t sg = ((sign >> i) & 1u) << 3;
                uint32_t k6 = st_e2m1_code(a[i] * r6), k4 = st_e2m1_code(a[i] * r4);
                e6 += fabsf(a[i] - st_e2m1_value(k6) * s6);
                e4 += fabsf(a[i] - st_e2m1_value(k4) * s4);
                if (i < 8u) { lo6 |= (k6 | sg) << (4u * i); lo4 |= (k4 | sg) << (4u * i); }
                else        { hi6 |= (k6 | sg) << (4u * (i - 8u)); hi4 |= (k4 | sg) << (4u * (i - 8u)); }
            }
            bool use4 = e4 < e6;
            uint32_t lo = use4 ? lo4 : lo6, hi = use4 ? hi4 : hi6;
            uint32_t sc_byte = use4 ? c4 : c6;
            const uint32_t w2_step = y_tile >> 1;
            const uint32_t half = y_tile & 1u;
            const uint32_t j0 = ((half << 1) + sub) << 1;
            const uint32_t j1 = j0 + 1u;
            const uint32_t fp0 = (j0 < 4u) ? (j0 << 1) : (((j0 - 4u) << 1) | 1u);
            const uint32_t fp1 = (j1 < 4u) ? (j1 << 1) : (((j1 - 4u) << 1) | 1u);
            const size_t prow = static_cast<size_t>(p0 + r);
            uint32_t* qw = reinterpret_cast<uint32_t*>(mq) + prow * (inter >> 3) + (w2_step << 3);
            qw[fp0] = lo;
            qw[fp1] = hi;
            ms[prow * (inter >> 4) + (y_tile << 1) + sub] = static_cast<uint8_t>(sc_byte);
            if (half == 0u && sub == 0u) {
                mo[prow * (inter >> 6) + w2_step] = outer;
            }
        }
    }
}



// Grid: (16, n_work, 1) — N-strip outer keeps 128-col block_out strip hot in L2 for atomics!
extern "C" __global__ __launch_bounds__(128, 4) void smalltide_qwen4_moe_w2_nvf4_grouped_m32(
    float* __restrict__ block_out,
    const uint8_t* __restrict__ mq,
    const uint8_t* __restrict__ ms,
    const uint8_t* __restrict__ pool,
    const uint32_t* __restrict__ work,
    const uint32_t* __restrict__ pairs,
    const uint32_t* __restrict__ route,
    uint64_t slab_stride,
    uint32_t hidden,
    uint32_t inter
) {
    __shared__ __align__(16) StNvf4M32W2Smem sm;
    const uint32_t y_tile = blockIdx.x; // 0..15 -> 128 output cols
    const uint32_t wi = blockIdx.y;
    const uint32_t np = min(work[wi * 4u + 2u], 32u);
    if (np == 0u) return;
    const uint32_t slot = work[wi * 4u + 0u];
    const uint32_t p0 = work[wi * 4u + 1u];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;

    if (tid < 32u) {
        sm.pair[tid] = pairs[p0 + min(tid, np - 1u)];
    }
    __syncthreads();

    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const size_t wst = inter >> 1; // 256 B
    const size_t sst = inter >> 4; //  32 B
    const uint32_t n0 = y_tile * 128u;
    const uint8_t* w_base = slab + hdr->w2_weight_offset + static_cast<size_t>(n0) * wst;
    const uint8_t* s_base = slab + hdr->w2_scale_offset + static_cast<size_t>(n0) * sst;
    const uint32_t n_steps = inter >> 6; // 8
    const uint32_t rows_used = (np + 15u) & ~15u;
    const bool has_r1 = (np > 16u);

    auto stage = [&](uint32_t st) {
        const uint32_t b = st & 1u;
        // A: 32 pairs x 32B = 64 x 16B loads (contiguous rows p0 + row!)
        if (tid < 64u) {
            uint32_t row = tid >> 1;
            uint32_t part = (tid & 1u) << 4;
            if (row < rows_used) {
                uint32_t a_idx = p0 + min(row, np - 1u);
                st_cp_async16(&sm.ad[b][row * 32u + part], mq + static_cast<size_t>(a_idx) * wst + st * 32u + part);
            }
        }
        // B: 128 outs x 32B = 256 x 16B loads (2 per thread)
        {
            uint32_t out0 = tid >> 1;
            uint32_t part = (tid & 1u) << 4;
            st_cp_async16(&sm.bd[b][out0 * 32u + part], w_base + static_cast<size_t>(out0) * wst + st * 32u + part);
            uint32_t out1 = out0 + 64u;
            st_cp_async16(&sm.bd[b][out1 * 32u + part], w_base + static_cast<size_t>(out1) * wst + st * 32u + part);
        }
        // Scales: A (32 u32), B (128 u32)
        if (tid < 32u && tid < rows_used) {
            uint32_t a_idx = p0 + min(tid, np - 1u);
            st_cp_async4(&sm.as[b][tid], ms + static_cast<size_t>(a_idx) * sst + st * 4u);
        }
        st_cp_async4(&sm.bs[b][tid], s_base + static_cast<size_t>(tid) * sst + st * 4u);
        st_cp_async_commit();
    };

    float c0[4][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
    float c1[4][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};

    stage(0u);
    for (uint32_t st = 0u; st < n_steps; ++st) {
        const uint32_t b = st & 1u;
        st_cp_async_wait(0u);
        __syncthreads();
        if (st + 1u < n_steps) stage(st + 1u);

        uint32_t b0[4], b1[4], sb[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t out = warp * 32u + j * 8u + g;
            const uint32_t* wd = reinterpret_cast<const uint32_t*>(&sm.bd[b][out * 32u]);
            b0[j] = wd[t];
            b1[j] = wd[4u + t];
            sb[j] = sm.bs[b][out];
        }
        {
            const uint32_t row_lo = g, row_hi = g + 8u;
            const unsigned long long lo = reinterpret_cast<const unsigned long long*>(&sm.ad[b][row_lo * 32u])[t];
            const unsigned long long hi = reinterpret_cast<const unsigned long long*>(&sm.ad[b][row_hi * 32u])[t];
            const uint32_t sa = sm.as[b][(t == 1u) ? row_hi : row_lo];
            const uint32_t a0 = static_cast<uint32_t>(lo), a2 = static_cast<uint32_t>(lo >> 32);
            const uint32_t a1 = static_cast<uint32_t>(hi), a3 = static_cast<uint32_t>(hi >> 32);
            #pragma unroll
            for (int j = 0; j < 4; ++j) st_mma_nvf4(c0[j], a0, a1, a2, a3, b0[j], b1[j], sa, sb[j]);
        }
        if (has_r1) {
            const uint32_t row_lo = 16u + g, row_hi = 24u + g;
            const unsigned long long lo = reinterpret_cast<const unsigned long long*>(&sm.ad[b][row_lo * 32u])[t];
            const unsigned long long hi = reinterpret_cast<const unsigned long long*>(&sm.ad[b][row_hi * 32u])[t];
            const uint32_t sa = sm.as[b][(t == 1u) ? row_hi : row_lo];
            const uint32_t a0 = static_cast<uint32_t>(lo), a2 = static_cast<uint32_t>(lo >> 32);
            const uint32_t a1 = static_cast<uint32_t>(hi), a3 = static_cast<uint32_t>(hi >> 32);
            #pragma unroll
            for (int j = 0; j < 4; ++j) st_mma_nvf4(c1[j], a0, a1, a2, a3, b0[j], b1[j], sa, sb[j]);
        }
    }

    const float osc = hdr->w2_outer_scale * 0.0625f;
    __syncthreads();
    float* s_out = reinterpret_cast<float*>(sm.bd); // 8192 B = 16 x 128 f32
    auto drain_group = [&](uint32_t r_base, const float (&cg)[4][4]) {
        uint32_t i_lo = r_base + g, i_hi = i_lo + 8u;
        float s_lo = 0.0f, s_hi = 0.0f;
        if (i_lo < np) {
            uint32_t pr = sm.pair[i_lo];
            s_lo = osc * ((route != nullptr) ? __uint_as_float(route[(pr >> 3) * 16u + 8u + (pr & 7u)]) : 1.0f);
        }
        if (i_hi < np) {
            uint32_t pr = sm.pair[i_hi];
            s_hi = osc * ((route != nullptr) ? __uint_as_float(route[(pr >> 3) * 16u + 8u + (pr & 7u)]) : 1.0f);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t n_loc = warp * 32u + j * 8u + 2u * t;
            *reinterpret_cast<float2*>(s_out + g * 128u + n_loc) = make_float2(cg[j][0] * s_lo, cg[j][1] * s_lo);
            *reinterpret_cast<float2*>(s_out + (g + 8u) * 128u + n_loc) = make_float2(cg[j][2] * s_hi, cg[j][3] * s_hi);
        }
        __syncthreads();
        uint32_t rows_g = min(16u, np - r_base);
        for (uint32_t sr = 0u; sr < rows_g; ++sr) {
            uint32_t tok_r = sm.pair[r_base + sr] >> 3;
            float val = s_out[sr * 128u + tid];
            float* dst = block_out + static_cast<size_t>(tok_r) * hidden + n0 + tid;
            asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;\n" :: "l"(dst), "f"(val) : "memory");
        }
    };
    drain_group(0u, c0);
    if (has_r1) {
        __syncthreads();
        drain_group(16u, c1);
    }
}

// ===========================================================================
// Track B (Wave 15-Stage 3): Zero-Duplication NVFP4 Dense Kernels (sm_120a+)
//
// Single linear row-major weight buffer:
//   w         [n_rows, k_cols / 2]  E2M1 packed nibbles (even -> low, odd -> high)
//   scales    [n_rows, k_cols / 16] E4M3FN block-16 scales (c6/c4 L1-optimal)
//   row_outer [n_rows]              FP32 outer scale per row (amax / 2688.0)
//
// Serves ALL THREE regimes from ONE 0.5625 B/elem buffer with 0 duplication:
//   - R == 1:     smalltide_dense_gemv_nvfp4_multi_efl2 (st_ld_nc_efl2_256b_256)
//   - R == 2..64: smalltide_dense_nvf4_m32_multi_efl2   (direct EFL2 m16n8k64 TC,
//                 0 weight SMEM, 4 CTAs/SM, 4x4 warp transpose -> 199 GB/s @ R=8!)
//   - M > 64:     smalltide_gemm_nvf4_staged_multi      (wraps st_nvf4_staged,
//                 128x128 tile, 43.5 KiB SMEM, 2 CTAs/SM, 194 TFLOPS on GB10!)
// ===========================================================================

__device__ __forceinline__ float st_dense_nvfp4_dot_u32_f16(uint32_t w, uint4 x4) {
    float4 ev, od;
    e2m1x8(w, ev, od);
    float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&x4.x));
    float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&x4.y));
    float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&x4.z));
    float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&x4.w));
    return fmaf(ev.x, f0.x, fmaf(od.x, f0.y, fmaf(ev.y, f1.x, fmaf(od.y, f1.y,
           fmaf(ev.z, f2.x, fmaf(od.z, f2.y, fmaf(ev.w, f3.x, od.w * f3.y)))))));
}

__device__ __forceinline__ float st_dense_nvfp4_dot_32b_f16(
    uint4 w_lo, uint4 w_hi, uint32_t sc4, const uint4* __restrict__ s_x8
) {
    half2 s01 = decode_fp8x2_half2(static_cast<uint16_t>(sc4 & 0xFFFFu));
    half2 s23 = decode_fp8x2_half2(static_cast<uint16_t>(sc4 >> 16));
    float a0 = st_dense_nvfp4_dot_u32_f16(w_lo.x, s_x8[0]) + st_dense_nvfp4_dot_u32_f16(w_lo.y, s_x8[1]);
    float a1 = st_dense_nvfp4_dot_u32_f16(w_lo.z, s_x8[2]) + st_dense_nvfp4_dot_u32_f16(w_lo.w, s_x8[3]);
    float a2 = st_dense_nvfp4_dot_u32_f16(w_hi.x, s_x8[4]) + st_dense_nvfp4_dot_u32_f16(w_hi.y, s_x8[5]);
    float a3 = st_dense_nvfp4_dot_u32_f16(w_hi.z, s_x8[6]) + st_dense_nvfp4_dot_u32_f16(w_hi.w, s_x8[7]);
    return fmaf(a0, __low2float(s01), fmaf(a1, __high2float(s01), fmaf(a2, __low2float(s23), a3 * __high2float(s23))));
}

// Kernel 0: 1-pass SMEM-cached activation quantizer (ANY cols % 64 == 0, cols <= 8192).
// Dynamic SMEM: cols * 4 bytes (max 32 KiB for cols=8192).
template <bool X_BF16>
__device__ __forceinline__ void st_dense_nvfp4_quant_rows_impl(
    uint8_t* __restrict__ q, uint8_t* __restrict__ s, float* __restrict__ o,
    const void* __restrict__ x, uint32_t cols, uint32_t x_stride
) {
    extern __shared__ float s_row_f[];
    const uint32_t row = blockIdx.x, tid = threadIdx.x, nblk = cols >> 4;
    const size_t row_off = static_cast<size_t>(row) * x_stride;

    float m = 0.0f;
    for (uint32_t blk = tid; blk < nblk; blk += blockDim.x) {
        const uint32_t c0 = blk << 4;
        float4* sf = reinterpret_cast<float4*>(s_row_f + c0);
        if constexpr (X_BF16) {
            const uint4* xv = reinterpret_cast<const uint4*>(
                reinterpret_cast<const __nv_bfloat16*>(x) + row_off + c0);
            uint4 u0 = xv[0], u1 = xv[1];
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                float2 f0 = __bfloat1622float2(b0[2 * i]);
                float2 f1 = __bfloat1622float2(b0[2 * i + 1]);
                sf[i] = make_float4(f0.x, f0.y, f1.x, f1.y);
                m = fmaxf(m, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
                float2 g0 = __bfloat1622float2(b1[2 * i]);
                float2 g1 = __bfloat1622float2(b1[2 * i + 1]);
                sf[2 + i] = make_float4(g0.x, g0.y, g1.x, g1.y);
                m = fmaxf(m, fmaxf(fmaxf(fabsf(g0.x), fabsf(g0.y)), fmaxf(fabsf(g1.x), fabsf(g1.y))));
            }
        } else {
            const float4* xv = reinterpret_cast<const float4*>(
                reinterpret_cast<const float*>(x) + row_off + c0);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float4 v = xv[i];
                sf[i] = v;
                m = fmaxf(m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
        }
    }
    #pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
    __shared__ float s_m[8];
    if ((tid & 31u) == 0u) s_m[tid >> 5] = m;
    __syncthreads();
    float amax = 0.0f;
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) { if (w < (blockDim.x >> 5)) amax = fmaxf(amax, s_m[w]); }
    const float outer = amax * (1.0f / 2688.0f);
    if (tid == 0u) o[row] = outer;
    const float inv_outer = outer > 0.0f ? 1.0f / outer : 0.0f;

    uint32_t* q_row = reinterpret_cast<uint32_t*>(q + static_cast<size_t>(row) * (cols >> 1));
    uint8_t* s_row = s + static_cast<size_t>(row) * nblk;
    for (uint32_t blk = tid; blk < nblk; blk += blockDim.x) {
        const float4* sf = reinterpret_cast<const float4*>(s_row_f + (blk << 4));
        float4 v0 = sf[0], v1 = sf[1], v2 = sf[2], v3 = sf[3];
        float sv[16] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
                        v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w};
        float bmax = 0.0f;
        uint32_t sign = 0u;
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            bmax = fmaxf(bmax, fabsf(sv[i]));
            sign |= (__float_as_uint(sv[i]) >> 31) << i;
        }
        uint32_t c6 = st_e4m3_encode_pos(bmax * (1.0f / 6.0f) * inv_outer);
        uint32_t c4 = st_e4m3_encode_pos(bmax * 0.25f * inv_outer);
        float s6 = st_e4m3_decode_pos(c6) * outer, s4 = st_e4m3_decode_pos(c4) * outer;
        float r6 = s6 > 0.0f ? 1.0f / s6 : 0.0f, r4 = s4 > 0.0f ? 1.0f / s4 : 0.0f;
        uint32_t lo6 = 0u, hi6 = 0u, lo4 = 0u, hi4 = 0u;
        float e6 = 0.0f, e4 = 0.0f;
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            float ai = fabsf(sv[i]);
            uint32_t sg = ((sign >> i) & 1u) << 3;
            uint32_t k6 = st_e2m1_code(ai * r6), k4 = st_e2m1_code(ai * r4);
            e6 += fabsf(ai - st_e2m1_value(k6) * s6);
            e4 += fabsf(ai - st_e2m1_value(k4) * s4);
            if (i < 8u) { lo6 |= (k6 | sg) << (4u * i); lo4 |= (k4 | sg) << (4u * i); }
            else { hi6 |= (k6 | sg) << (4u * (i - 8u)); hi4 |= (k4 | sg) << (4u * (i - 8u)); }
        }
        bool use4 = e4 < e6;
        uint32_t step = blk >> 2, j0 = (blk & 3u) << 1;
        uint32_t p0 = j0 < 4u ? (j0 << 1) : (((j0 - 4u) << 1) | 1u);
        uint32_t j1 = j0 + 1u;
        uint32_t p1 = j1 < 4u ? (j1 << 1) : (((j1 - 4u) << 1) | 1u);
        uint32_t* qw = q_row + (step << 3);
        qw[p0] = use4 ? lo4 : lo6;
        qw[p1] = use4 ? hi4 : hi6;
        s_row[blk] = static_cast<uint8_t>(use4 ? c4 : c6);
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_dense_nvfp4_quant_rows_f32(
    uint8_t* __restrict__ q, uint8_t* __restrict__ s, float* __restrict__ o,
    const float* __restrict__ x, uint32_t cols, uint32_t x_stride
) {
    st_dense_nvfp4_quant_rows_impl<false>(q, s, o, x, cols, x_stride);
}

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_dense_nvfp4_quant_rows_bf16(
    uint8_t* __restrict__ q, uint8_t* __restrict__ s, float* __restrict__ o,
    const __nv_bfloat16* __restrict__ x, uint32_t cols, uint32_t x_stride
) {
    st_dense_nvfp4_quant_rows_impl<true>(q, s, o, x, cols, x_stride);
}

// Pass-by-value multi-segment descriptor (up to 4 segments sharing x and k_cols, 0 malloc!)
struct StDenseNvfp4Seg {
    const uint8_t* w;
    const uint8_t* s;
    const float* row_outer;
    void* y;
    uint32_t n_rows;
    uint32_t y_stride;
};
struct StDenseNvfp4MultiArgs {
    StDenseNvfp4Seg seg[4];
    uint32_t num_segs;
    uint32_t k_cols;
};

// Kernel 1 (R == 1): EFL2 SIMT multi-segment GEMV (stages x as fp16 in SMEM).
// Dynamic SMEM: k_cols * 2 bytes (max 16 KiB for k_cols=8192).
template <int SUBWARP, bool X_BF16, bool Y_BF16>
__device__ __forceinline__ void st_dense_gemv_nvfp4_multi_efl2_impl(
    const StDenseNvfp4MultiArgs& args, const void* __restrict__ x
) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    uint4* s_x = reinterpret_cast<uint4*>(smem_raw);
    const uint32_t tid = threadIdx.x;
    const uint32_t K = args.k_cols;
    const uint32_t k_vec8 = K >> 3;
    for (uint32_t u = tid; u < k_vec8; u += 128u) {
        uint4 packed;
        if constexpr (X_BF16) {
            uint4 b = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(x) + u * 8u);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&b);
            half2 h0 = __float22half2_rn(__bfloat1622float2(b2[0]));
            half2 h1 = __float22half2_rn(__bfloat1622float2(b2[1]));
            half2 h2 = __float22half2_rn(__bfloat1622float2(b2[2]));
            half2 h3 = __float22half2_rn(__bfloat1622float2(b2[3]));
            packed = make_uint4(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1),
                                *reinterpret_cast<uint32_t*>(&h2), *reinterpret_cast<uint32_t*>(&h3));
        } else {
            const float4* xf = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(x) + u * 8u);
            float4 a = xf[0], b = xf[1];
            half2 h0 = __float22half2_rn(make_float2(a.x, a.y));
            half2 h1 = __float22half2_rn(make_float2(a.z, a.w));
            half2 h2 = __float22half2_rn(make_float2(b.x, b.y));
            half2 h3 = __float22half2_rn(make_float2(b.z, b.w));
            packed = make_uint4(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1),
                                *reinterpret_cast<uint32_t*>(&h2), *reinterpret_cast<uint32_t*>(&h3));
        }
        s_x[u] = packed;
    }
    __syncthreads();

    constexpr uint32_t ROWS_PER_CTA = 128u / SUBWARP;
    const uint32_t global_row = blockIdx.x * ROWS_PER_CTA + (tid / SUBWARP);
    const uint32_t slane = tid & (SUBWARP - 1u);

    uint32_t off = 0u;
    int seg_i = -1;
    uint32_t local_row = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < static_cast<int>(args.num_segs)) {
            if (seg_i < 0 && global_row < off + args.seg[i].n_rows) {
                seg_i = i;
                local_row = global_row - off;
            }
            off += args.seg[i].n_rows;
        }
    }
    if (seg_i < 0) return;
    const StDenseNvfp4Seg sg = args.seg[seg_i];
    const uint8_t* w_row = sg.w + static_cast<size_t>(local_row) * (K >> 1);
    const uint32_t* s_row = reinterpret_cast<const uint32_t*>(sg.s + static_cast<size_t>(local_row) * (K >> 4));
    const uint32_t chunks = K >> 6;

    float acc = 0.0f;
    if constexpr (SUBWARP == 32) {
        if (chunks == 64u) {
            uint4 l0, h0, l1, h1;
            st_ld_nc_efl2_256b_256(w_row + slane * 32u, l0, h0);
            st_ld_nc_efl2_256b_256(w_row + (slane + 32u) * 32u, l1, h1);
            acc = st_dense_nvfp4_dot_32b_f16(l0, h0, __ldg(s_row + slane), s_x + slane * 8u)
                + st_dense_nvfp4_dot_32b_f16(l1, h1, __ldg(s_row + slane + 32u), s_x + (slane + 32u) * 8u);
        } else {
            for (uint32_t ch = slane; ch < chunks; ch += 32u) {
                uint4 wl, wh;
                st_ld_nc_efl2_256b_256(w_row + ch * 32u, wl, wh);
                acc += st_dense_nvfp4_dot_32b_f16(wl, wh, __ldg(s_row + ch), s_x + ch * 8u);
            }
        }
    } else {
        for (uint32_t ch = slane; ch < chunks; ch += SUBWARP) {
            uint4 wl, wh;
            st_ld_nc_efl2_256b_256(w_row + ch * 32u, wl, wh);
            acc += st_dense_nvfp4_dot_32b_f16(wl, wh, __ldg(s_row + ch), s_x + ch * 8u);
        }
    }
    #pragma unroll
    for (uint32_t d = SUBWARP / 2; d > 0u; d >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, d);
    }
    if (slane == 0u) {
        float v = acc * __ldg(sg.row_outer + local_row);
        if constexpr (Y_BF16) {
            reinterpret_cast<__nv_bfloat16*>(sg.y)[local_row] = __float2bfloat16_rn(v);
        } else {
            reinterpret_cast<float*>(sg.y)[local_row] = v;
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void smalltide_dense_gemv_nvfp4_multi_f32(
    StDenseNvfp4MultiArgs args, const float* __restrict__ x
) {
    if (args.k_cols >= 1024u) st_dense_gemv_nvfp4_multi_efl2_impl<32, false, false>(args, x);
    else if (args.k_cols >= 512u) st_dense_gemv_nvfp4_multi_efl2_impl<8, false, false>(args, x);
    else st_dense_gemv_nvfp4_multi_efl2_impl<4, false, false>(args, x);
}

extern "C" __global__ __launch_bounds__(128, 4) void smalltide_dense_gemv_nvfp4_multi_bf16out(
    StDenseNvfp4MultiArgs args, const float* __restrict__ x
) {
    if (args.k_cols >= 1024u) st_dense_gemv_nvfp4_multi_efl2_impl<32, false, true>(args, x);
    else if (args.k_cols >= 512u) st_dense_gemv_nvfp4_multi_efl2_impl<8, false, true>(args, x);
    else st_dense_gemv_nvfp4_multi_efl2_impl<4, false, true>(args, x);
}

// Kernel 2 (R == 2..64): Direct EFL2 hardware m16n8k64 TC multi-segment (N_TILE=32, 4 CTAs/SM!).
// Zero shared memory for weights, 100% coalesced 128B EFL2 loads, 4x4 warp transpose.
template <bool Y_BF16>
__device__ __forceinline__ void st_dense_nvf4_m32_multi_efl2_impl(
    const StDenseNvfp4MultiArgs& args,
    const uint8_t* __restrict__ xq,
    const uint8_t* __restrict__ xs,
    const float* __restrict__ xo,
    uint32_t r_count
) {
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    const uint32_t m0 = blockIdx.y << 5;
    if (m0 >= r_count) return;
    const uint32_t np = min(r_count - m0, 32u);
    const bool has_r1 = (np > 16u);
    const uint32_t nt_g = blockIdx.x;

    uint32_t tile_off = 0u;
    int seg_i = -1;
    uint32_t n0 = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < static_cast<int>(args.num_segs)) {
            uint32_t nt = args.seg[i].n_rows >> 5;
            if (seg_i < 0 && nt_g < tile_off + nt) {
                seg_i = i;
                n0 = (nt_g - tile_off) << 5;
            }
            tile_off += nt;
        }
    }
    if (seg_i < 0) return;
    const StDenseNvfp4Seg sg = args.seg[seg_i];
    const uint32_t out = n0 + warp * 8u + g;
    const uint32_t K = args.k_cols;
    const size_t wst = K >> 1, sst = K >> 4;
    const uint32_t n_k256 = K >> 8;
    const uint32_t rows_used = (np + 15u) & ~15u;

    __shared__ __align__(16) uint8_t s_ad[2][32 * 128];
    __shared__ __align__(16) uint32_t s_as[2][32 * 4];
    auto stage_a = [&](uint32_t ch) {
        uint32_t b = ch & 1u;
        for (uint32_t u = tid; u < 256u; u += 128u) {
            uint32_t r = u >> 3, p = (u & 7u) << 4;
            if (r < rows_used) {
                st_cp_async16(&s_ad[b][r * 128u + p], xq + static_cast<size_t>(m0 + min(r, np - 1u)) * wst + ch * 128u + p);
            }
        }
        uint32_t r = tid >> 2, s = tid & 3u;
        if (r < rows_used) {
            st_cp_async4(&s_as[b][r * 4u + s], xs + static_cast<size_t>(m0 + min(r, np - 1u)) * sst + ch * 16u + s * 4u);
        }
        st_cp_async_commit();
    };

    float c0[4] = {0.f, 0.f, 0.f, 0.f};
    float c1[4] = {0.f, 0.f, 0.f, 0.f};
    if (n_k256 > 0u) stage_a(0u);
    for (uint32_t ch = 0u; ch < n_k256; ++ch) {
        const uint32_t b = ch & 1u;
        uint4 wlo, whi;
        st_ld_nc_efl2_256b_256(sg.w + static_cast<size_t>(out) * wst + ch * 128u + t * 32u, wlo, whi);
        uint32_t sb_mine = __ldg(reinterpret_cast<const uint32_t*>(sg.s + static_cast<size_t>(out) * sst + ch * 16u) + t);
        st_cp_async_wait(0u);
        __syncthreads();
        if (ch + 1u < n_k256) stage_a(ch + 1u);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint32_t src = (g << 2) | s;
            uint32_t x0 = __shfl_sync(0xFFFFFFFFu, wlo.x, src), x1 = __shfl_sync(0xFFFFFFFFu, wlo.y, src);
            uint32_t x2 = __shfl_sync(0xFFFFFFFFu, wlo.z, src), x3 = __shfl_sync(0xFFFFFFFFu, wlo.w, src);
            uint32_t y0 = __shfl_sync(0xFFFFFFFFu, whi.x, src), y1 = __shfl_sync(0xFFFFFFFFu, whi.y, src);
            uint32_t y2 = __shfl_sync(0xFFFFFFFFu, whi.z, src), y3 = __shfl_sync(0xFFFFFFFFu, whi.w, src);
            uint32_t b0 = (t == 0u) ? x0 : ((t == 1u) ? x1 : ((t == 2u) ? x2 : x3));
            uint32_t b1 = (t == 0u) ? y0 : ((t == 1u) ? y1 : ((t == 2u) ? y2 : y3));
            uint32_t sb = __shfl_sync(0xFFFFFFFFu, sb_mine, src);
            uint32_t rl0 = g, rh0 = g + 8u;
            unsigned long long lo0 = reinterpret_cast<const unsigned long long*>(&s_ad[b][rl0 * 128u + s * 32u])[t];
            unsigned long long hi0 = reinterpret_cast<const unsigned long long*>(&s_ad[b][rh0 * 128u + s * 32u])[t];
            uint32_t sa0 = s_as[b][((t == 1u) ? rh0 : rl0) * 4u + s];
            st_mma_nvf4(c0, static_cast<uint32_t>(lo0), static_cast<uint32_t>(hi0), static_cast<uint32_t>(lo0 >> 32), static_cast<uint32_t>(hi0 >> 32), b0, b1, sa0, sb);
            if (has_r1) {
                uint32_t rl1 = 16u + g, rh1 = 24u + g;
                unsigned long long lo1 = reinterpret_cast<const unsigned long long*>(&s_ad[b][rl1 * 128u + s * 32u])[t];
                unsigned long long hi1 = reinterpret_cast<const unsigned long long*>(&s_ad[b][rh1 * 128u + s * 32u])[t];
                uint32_t sa1 = s_as[b][((t == 1u) ? rh1 : rl1) * 4u + s];
                st_mma_nvf4(c1, static_cast<uint32_t>(lo1), static_cast<uint32_t>(hi1), static_cast<uint32_t>(lo1 >> 32), static_cast<uint32_t>(hi1 >> 32), b0, b1, sa1, sb);
            }
        }
    }
    auto wg = [&](uint32_t rb, const float (&cg)[4]) {
        const uint32_t il = rb + g, ih = il + 8u;
        const float ol = (il < np) ? __ldg(xo + m0 + il) : 0.0f;
        const float oh = (ih < np) ? __ldg(xo + m0 + ih) : 0.0f;
        const uint32_t na = n0 + warp * 8u + 2u * t;
        const float r0 = __ldg(sg.row_outer + na), r1 = __ldg(sg.row_outer + na + 1u);
        if (il < np) {
            float v0 = cg[0] * ol * r0, v1 = cg[1] * ol * r1;
            size_t yi = static_cast<size_t>(m0 + il) * sg.y_stride + na;
            if constexpr (Y_BF16) *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(sg.y) + yi) = __floats2bfloat162_rn(v0, v1);
            else *reinterpret_cast<float2*>(reinterpret_cast<float*>(sg.y) + yi) = make_float2(v0, v1);
        }
        if (ih < np) {
            float v2 = cg[2] * oh * r0, v3 = cg[3] * oh * r1;
            size_t yi = static_cast<size_t>(m0 + ih) * sg.y_stride + na;
            if constexpr (Y_BF16) *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(sg.y) + yi) = __floats2bfloat162_rn(v2, v3);
            else *reinterpret_cast<float2*>(reinterpret_cast<float*>(sg.y) + yi) = make_float2(v2, v3);
        }
    };
    wg(0u, c0);
    if (has_r1) wg(16u, c1);
}

extern "C" __global__ __launch_bounds__(128, 4) void smalltide_dense_nvf4_m32_multi_f32(
    StDenseNvfp4MultiArgs args,
    const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, const float* __restrict__ xo, uint32_t r_count
) {
    st_dense_nvf4_m32_multi_efl2_impl<false>(args, xq, xs, xo, r_count);
}

extern "C" __global__ __launch_bounds__(128, 4) void smalltide_dense_nvf4_m32_multi_bf16(
    StDenseNvfp4MultiArgs args,
    const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, const float* __restrict__ xo, uint32_t r_count
) {
    st_dense_nvf4_m32_multi_efl2_impl<true>(args, xq, xs, xo, r_count);
}

// Wave 25B.2 (33 <= R <= 64): Single-pass M=64 EFL2 hardware m16n8k64 TC multi-segment (N_TILE=32, 2 CTAs/SM!).
// Eliminates gridY=2 double-weight-read of 598.9 MiB DFlash2 NVFP4 weights on B=8 (R=64)!
template <bool Y_BF16>
__device__ __forceinline__ void st_dense_nvf4_m64_multi_efl2_impl(
    const StDenseNvfp4MultiArgs& args,
    const uint8_t* __restrict__ xq,
    const uint8_t* __restrict__ xs,
    const float* __restrict__ xo,
    uint32_t r_count
) {
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    const uint32_t m0 = blockIdx.y << 6;
    if (m0 >= r_count) return;
    const uint32_t np = min(r_count - m0, 64u);
    const bool has_r1 = (np > 16u);
    const bool has_r2 = (np > 32u);
    const bool has_r3 = (np > 48u);
    const uint32_t nt_g = blockIdx.x;

    uint32_t tile_off = 0u;
    int seg_i = -1;
    uint32_t n0 = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < static_cast<int>(args.num_segs)) {
            uint32_t nt = args.seg[i].n_rows >> 5;
            if (seg_i < 0 && nt_g < tile_off + nt) {
                seg_i = i;
                n0 = (nt_g - tile_off) << 5;
            }
            tile_off += nt;
        }
    }
    if (seg_i < 0) return;
    const StDenseNvfp4Seg sg = args.seg[seg_i];
    const uint32_t out = n0 + warp * 8u + g;
    const uint32_t K = args.k_cols;
    const size_t wst = K >> 1, sst = K >> 4;
    const uint32_t n_k256 = K >> 8;
    const uint32_t rows_used = (np + 15u) & ~15u;

    __shared__ __align__(16) uint8_t s_ad[2][64 * 128];
    __shared__ __align__(16) uint32_t s_as[2][64 * 4];
    auto stage_a = [&](uint32_t ch) {
        uint32_t b = ch & 1u;
        for (uint32_t u = tid; u < 512u; u += 128u) {
            uint32_t r = u >> 3, p = (u & 7u) << 4;
            if (r < rows_used) {
                st_cp_async16(&s_ad[b][r * 128u + p], xq + static_cast<size_t>(m0 + min(r, np - 1u)) * wst + ch * 128u + p);
            }
        }
        for (uint32_t u = tid; u < 256u; u += 128u) {
            uint32_t r = u >> 2, s = u & 3u;
            if (r < rows_used) {
                st_cp_async4(&s_as[b][r * 4u + s], xs + static_cast<size_t>(m0 + min(r, np - 1u)) * sst + ch * 16u + s * 4u);
            }
        }
        st_cp_async_commit();
    };

    float c0[4] = {0.f, 0.f, 0.f, 0.f};
    float c1[4] = {0.f, 0.f, 0.f, 0.f};
    float c2[4] = {0.f, 0.f, 0.f, 0.f};
    float c3[4] = {0.f, 0.f, 0.f, 0.f};
    if (n_k256 > 0u) stage_a(0u);
    for (uint32_t ch = 0u; ch < n_k256; ++ch) {
        const uint32_t b = ch & 1u;
        uint4 wlo, whi;
        st_ld_nc_efl2_256b_256(sg.w + static_cast<size_t>(out) * wst + ch * 128u + t * 32u, wlo, whi);
        uint32_t sb_mine = __ldg(reinterpret_cast<const uint32_t*>(sg.s + static_cast<size_t>(out) * sst + ch * 16u) + t);
        st_cp_async_wait(0u);
        __syncthreads();
        if (ch + 1u < n_k256) stage_a(ch + 1u);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint32_t src = (g << 2) | s;
            uint32_t x0 = __shfl_sync(0xFFFFFFFFu, wlo.x, src), x1 = __shfl_sync(0xFFFFFFFFu, wlo.y, src);
            uint32_t x2 = __shfl_sync(0xFFFFFFFFu, wlo.z, src), x3 = __shfl_sync(0xFFFFFFFFu, wlo.w, src);
            uint32_t y0 = __shfl_sync(0xFFFFFFFFu, whi.x, src), y1 = __shfl_sync(0xFFFFFFFFu, whi.y, src);
            uint32_t y2 = __shfl_sync(0xFFFFFFFFu, whi.z, src), y3 = __shfl_sync(0xFFFFFFFFu, whi.w, src);
            uint32_t b0 = (t == 0u) ? x0 : ((t == 1u) ? x1 : ((t == 2u) ? x2 : x3));
            uint32_t b1 = (t == 0u) ? y0 : ((t == 1u) ? y1 : ((t == 2u) ? y2 : y3));
            uint32_t sb = __shfl_sync(0xFFFFFFFFu, sb_mine, src);
            {
                uint32_t rl0 = g, rh0 = g + 8u;
                unsigned long long lo0 = reinterpret_cast<const unsigned long long*>(&s_ad[b][rl0 * 128u + s * 32u])[t];
                unsigned long long hi0 = reinterpret_cast<const unsigned long long*>(&s_ad[b][rh0 * 128u + s * 32u])[t];
                uint32_t sa0 = s_as[b][((t == 1u) ? rh0 : rl0) * 4u + s];
                st_mma_nvf4(c0, static_cast<uint32_t>(lo0), static_cast<uint32_t>(hi0), static_cast<uint32_t>(lo0 >> 32), static_cast<uint32_t>(hi0 >> 32), b0, b1, sa0, sb);
            }
            if (has_r1) {
                uint32_t rl1 = 16u + g, rh1 = 24u + g;
                unsigned long long lo1 = reinterpret_cast<const unsigned long long*>(&s_ad[b][rl1 * 128u + s * 32u])[t];
                unsigned long long hi1 = reinterpret_cast<const unsigned long long*>(&s_ad[b][rh1 * 128u + s * 32u])[t];
                uint32_t sa1 = s_as[b][((t == 1u) ? rh1 : rl1) * 4u + s];
                st_mma_nvf4(c1, static_cast<uint32_t>(lo1), static_cast<uint32_t>(hi1), static_cast<uint32_t>(lo1 >> 32), static_cast<uint32_t>(hi1 >> 32), b0, b1, sa1, sb);
            }
            if (has_r2) {
                uint32_t rl2 = 32u + g, rh2 = 40u + g;
                unsigned long long lo2 = reinterpret_cast<const unsigned long long*>(&s_ad[b][rl2 * 128u + s * 32u])[t];
                unsigned long long hi2 = reinterpret_cast<const unsigned long long*>(&s_ad[b][rh2 * 128u + s * 32u])[t];
                uint32_t sa2 = s_as[b][((t == 1u) ? rh2 : rl2) * 4u + s];
                st_mma_nvf4(c2, static_cast<uint32_t>(lo2), static_cast<uint32_t>(hi2), static_cast<uint32_t>(lo2 >> 32), static_cast<uint32_t>(hi2 >> 32), b0, b1, sa2, sb);
            }
            if (has_r3) {
                uint32_t rl3 = 48u + g, rh3 = 56u + g;
                unsigned long long lo3 = reinterpret_cast<const unsigned long long*>(&s_ad[b][rl3 * 128u + s * 32u])[t];
                unsigned long long hi3 = reinterpret_cast<const unsigned long long*>(&s_ad[b][rh3 * 128u + s * 32u])[t];
                uint32_t sa3 = s_as[b][((t == 1u) ? rh3 : rl3) * 4u + s];
                st_mma_nvf4(c3, static_cast<uint32_t>(lo3), static_cast<uint32_t>(hi3), static_cast<uint32_t>(lo3 >> 32), static_cast<uint32_t>(hi3 >> 32), b0, b1, sa3, sb);
            }
        }
    }
    auto wg = [&](uint32_t rb, const float (&cg)[4]) {
        const uint32_t il = rb + g, ih = il + 8u;
        const float ol = (il < np) ? __ldg(xo + m0 + il) : 0.0f;
        const float oh = (ih < np) ? __ldg(xo + m0 + ih) : 0.0f;
        const uint32_t na = n0 + warp * 8u + 2u * t;
        const float r0 = __ldg(sg.row_outer + na), r1 = __ldg(sg.row_outer + na + 1u);
        if (il < np) {
            float v0 = cg[0] * ol * r0, v1 = cg[1] * ol * r1;
            size_t yi = static_cast<size_t>(m0 + il) * sg.y_stride + na;
            if constexpr (Y_BF16) *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(sg.y) + yi) = __floats2bfloat162_rn(v0, v1);
            else *reinterpret_cast<float2*>(reinterpret_cast<float*>(sg.y) + yi) = make_float2(v0, v1);
        }
        if (ih < np) {
            float v2 = cg[2] * oh * r0, v3 = cg[3] * oh * r1;
            size_t yi = static_cast<size_t>(m0 + ih) * sg.y_stride + na;
            if constexpr (Y_BF16) *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(sg.y) + yi) = __floats2bfloat162_rn(v2, v3);
            else *reinterpret_cast<float2*>(reinterpret_cast<float*>(sg.y) + yi) = make_float2(v2, v3);
        }
    };
    wg(0u, c0);
    if (has_r1) wg(16u, c1);
    if (has_r2) wg(32u, c2);
    if (has_r3) wg(48u, c3);
}

extern "C" __global__ __launch_bounds__(128, 2) void smalltide_dense_nvf4_m64_multi_f32(
    StDenseNvfp4MultiArgs args,
    const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, const float* __restrict__ xo, uint32_t r_count
) {
    st_dense_nvf4_m64_multi_efl2_impl<false>(args, xq, xs, xo, r_count);
}

extern "C" __global__ __launch_bounds__(128, 2) void smalltide_dense_nvf4_m64_multi_bf16(
    StDenseNvfp4MultiArgs args,
    const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, const float* __restrict__ xo, uint32_t r_count
) {
    st_dense_nvf4_m64_multi_efl2_impl<true>(args, xq, xs, xo, r_count);
}

// Kernel 2b (small N <= 256, K >= 4096, R=16..64): 4-way split-K EFL2 m16n8k64 TC (N_TILE=8 -> 32 CTAs for hc_down!).
template <bool Y_BF16>
__device__ __forceinline__ void st_dense_nvf4_m32_splitk4_impl(
    const StDenseNvfp4Seg& sg, uint32_t K,
    const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, const float* __restrict__ xo, uint32_t r_count
) {
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    const uint32_t m0 = blockIdx.y << 5;
    if (m0 >= r_count) return;
    const uint32_t np = min(r_count - m0, 32u);
    const bool has_r1 = (np > 16u);
    const uint32_t n0 = blockIdx.x << 3, out = n0 + g;
    const size_t wst = K >> 1, sst = K >> 4;
    const uint32_t n_k256 = K >> 8;
    const uint32_t k_per_w = n_k256 >> 2;
    const uint32_t ch0 = warp * k_per_w, ch1 = ch0 + k_per_w;
    __shared__ __align__(16) float s_red[4][32 * 8];
    float c0[4] = {0.f, 0.f, 0.f, 0.f};
    float c1[4] = {0.f, 0.f, 0.f, 0.f};
    for (uint32_t ch = ch0; ch < ch1; ++ch) {
        uint4 wlo, whi;
        st_ld_nc_efl2_256b_256(sg.w + static_cast<size_t>(out) * wst + ch * 128u + t * 32u, wlo, whi);
        uint32_t sb_mine = __ldg(reinterpret_cast<const uint32_t*>(sg.s + static_cast<size_t>(out) * sst + ch * 16u) + t);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint32_t src = (g << 2) | s;
            uint32_t x0 = __shfl_sync(0xFFFFFFFFu, wlo.x, src), x1 = __shfl_sync(0xFFFFFFFFu, wlo.y, src);
            uint32_t x2 = __shfl_sync(0xFFFFFFFFu, wlo.z, src), x3 = __shfl_sync(0xFFFFFFFFu, wlo.w, src);
            uint32_t y0 = __shfl_sync(0xFFFFFFFFu, whi.x, src), y1 = __shfl_sync(0xFFFFFFFFu, whi.y, src);
            uint32_t y2 = __shfl_sync(0xFFFFFFFFu, whi.z, src), y3 = __shfl_sync(0xFFFFFFFFu, whi.w, src);
            uint32_t b0 = (t == 0u) ? x0 : ((t == 1u) ? x1 : ((t == 2u) ? x2 : x3));
            uint32_t b1 = (t == 0u) ? y0 : ((t == 1u) ? y1 : ((t == 2u) ? y2 : y3));
            uint32_t sb = __shfl_sync(0xFFFFFFFFu, sb_mine, src);
            uint32_t rl0 = m0 + min(g, np - 1u), rh0 = m0 + min(g + 8u, np - 1u);
            unsigned long long lo0 = __ldg(reinterpret_cast<const unsigned long long*>(xq + static_cast<size_t>(rl0) * wst + ch * 128u + s * 32u) + t);
            unsigned long long hi0 = __ldg(reinterpret_cast<const unsigned long long*>(xq + static_cast<size_t>(rh0) * wst + ch * 128u + s * 32u) + t);
            uint32_t sa0 = __ldg(reinterpret_cast<const uint32_t*>(xs + static_cast<size_t>((t == 1u) ? rh0 : rl0) * sst + ch * 16u) + s);
            st_mma_nvf4(c0, static_cast<uint32_t>(lo0), static_cast<uint32_t>(hi0), static_cast<uint32_t>(lo0 >> 32), static_cast<uint32_t>(hi0 >> 32), b0, b1, sa0, sb);
            if (has_r1) {
                uint32_t rl1 = m0 + min(16u + g, np - 1u), rh1 = m0 + min(24u + g, np - 1u);
                unsigned long long lo1 = __ldg(reinterpret_cast<const unsigned long long*>(xq + static_cast<size_t>(rl1) * wst + ch * 128u + s * 32u) + t);
                unsigned long long hi1 = __ldg(reinterpret_cast<const unsigned long long*>(xq + static_cast<size_t>(rh1) * wst + ch * 128u + s * 32u) + t);
                uint32_t sa1 = __ldg(reinterpret_cast<const uint32_t*>(xs + static_cast<size_t>((t == 1u) ? rh1 : rl1) * sst + ch * 16u) + s);
                st_mma_nvf4(c1, static_cast<uint32_t>(lo1), static_cast<uint32_t>(hi1), static_cast<uint32_t>(lo1 >> 32), static_cast<uint32_t>(hi1 >> 32), b0, b1, sa1, sb);
            }
        }
    }
    s_red[warp][g * 8u + 2u * t + 0u] = c0[0];
    s_red[warp][g * 8u + 2u * t + 1u] = c0[1];
    s_red[warp][(g + 8u) * 8u + 2u * t + 0u] = c0[2];
    s_red[warp][(g + 8u) * 8u + 2u * t + 1u] = c0[3];
    if (has_r1) {
        s_red[warp][(16u + g) * 8u + 2u * t + 0u] = c1[0];
        s_red[warp][(16u + g) * 8u + 2u * t + 1u] = c1[1];
        s_red[warp][(24u + g) * 8u + 2u * t + 0u] = c1[2];
        s_red[warp][(24u + g) * 8u + 2u * t + 1u] = c1[3];
    }
    __syncthreads();
    for (uint32_t i = tid; i < np * 8u; i += 128u) {
        uint32_t r = i >> 3, c = i & 7u;
        float v = (s_red[0][i] + s_red[1][i] + s_red[2][i] + s_red[3][i]) * __ldg(xo + m0 + r) * __ldg(sg.row_outer + n0 + c);
        size_t yi = static_cast<size_t>(m0 + r) * sg.y_stride + n0 + c;
        if constexpr (Y_BF16) reinterpret_cast<__nv_bfloat16*>(sg.y)[yi] = __float2bfloat16_rn(v);
        else reinterpret_cast<float*>(sg.y)[yi] = v;
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void smalltide_dense_nvf4_m32_splitk4_f32(
    StDenseNvfp4Seg sg, uint32_t k_cols,
    const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, const float* __restrict__ xo, uint32_t r_count
) {
    st_dense_nvf4_m32_splitk4_impl<false>(sg, k_cols, xq, xs, xo, r_count);
}

extern "C" __global__ __launch_bounds__(128, 4) void smalltide_dense_nvf4_m32_splitk4_bf16(
    StDenseNvfp4Seg sg, uint32_t k_cols,
    const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, const float* __restrict__ xo, uint32_t r_count
) {
    st_dense_nvf4_m32_splitk4_impl<true>(sg, k_cols, xq, xs, xo, r_count);
}

// Kernel 3 (M > 64): Staged 128x128 prefill multi-segment wrapping st_nvf4_staged<true, false, true>.
template <bool Y_BF16>
__device__ __forceinline__ void st_gemm_nvf4_staged_multi_impl(
    const StDenseNvfp4MultiArgs& args,
    const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, const float* __restrict__ xo, uint32_t m_rows
) {
    __shared__ __align__(16) StNvf4Smem sm;
    const uint32_t m0 = blockIdx.x * ST_NVF4_ROWS;
    const uint32_t nt_g = blockIdx.y;
    if (m0 >= m_rows) return;
    const uint32_t np = min(m_rows - m0, static_cast<uint32_t>(ST_NVF4_ROWS));

    uint32_t tile_off = 0u;
    int seg_i = -1;
    uint32_t n0 = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < static_cast<int>(args.num_segs)) {
            uint32_t nt = args.seg[i].n_rows >> 7;
            if (seg_i < 0 && nt_g < tile_off + nt) {
                seg_i = i;
                n0 = (nt_g - tile_off) << 7;
            }
            tile_off += nt;
        }
    }
    if (seg_i < 0) return;
    const StDenseNvfp4Seg sg = args.seg[seg_i];
    const uint32_t K = args.k_cols;
    const size_t wst = K >> 1, sst = K >> 4;
    const uint32_t n_steps = K >> 6;

    float c[4][4][4];
    st_nvf4_staged<true, false, true>(
        c, sm,
        xq, wst, xs, sst, 0u,
        sg.w + static_cast<size_t>(n0) * wst, wst,
        sg.s + static_cast<size_t>(n0) * sst, sst,
        n_steps, np, m0
    );

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    const uint32_t wr = warp / ST_NVF4_WN, wn = warp % ST_NVF4_WN;
    if (wr * 64u >= np) return;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint32_t il = wr * 64u + 16u * r + g, ih = il + 8u;
        const float ol = (il < np) ? __ldg(xo + m0 + il) : 0.0f;
        const float oh = (ih < np) ? __ldg(xo + m0 + ih) : 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t na = n0 + wn * 32u + 8u * j + 2u * t;
            const float r0 = __ldg(sg.row_outer + na), r1 = __ldg(sg.row_outer + na + 1u);
            if (il < np) {
                float v0 = c[r][j][0] * ol * r0, v1 = c[r][j][1] * ol * r1;
                size_t yi = static_cast<size_t>(m0 + il) * sg.y_stride + na;
                if constexpr (Y_BF16) *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(sg.y) + yi) = __floats2bfloat162_rn(v0, v1);
                else *reinterpret_cast<float2*>(reinterpret_cast<float*>(sg.y) + yi) = make_float2(v0, v1);
            }
            if (ih < np) {
                float v2 = c[r][j][2] * oh * r0, v3 = c[r][j][3] * oh * r1;
                size_t yi = static_cast<size_t>(m0 + ih) * sg.y_stride + na;
                if constexpr (Y_BF16) *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(sg.y) + yi) = __floats2bfloat162_rn(v2, v3);
                else *reinterpret_cast<float2*>(reinterpret_cast<float*>(sg.y) + yi) = make_float2(v2, v3);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_gemm_nvf4_staged_multi_f32(
    StDenseNvfp4MultiArgs args,
    const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, const float* __restrict__ xo, uint32_t m_rows
) {
    st_gemm_nvf4_staged_multi_impl<false>(args, xq, xs, xo, m_rows);
}

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_gemm_nvf4_staged_multi_bf16(
    StDenseNvfp4MultiArgs args,
    const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, const float* __restrict__ xo, uint32_t m_rows
) {
    st_gemm_nvf4_staged_multi_impl<true>(args, xq, xs, xo, m_rows);
}



// Fused SwiGLU BF16 -> NVFP4 (fragment order) for shared_down_proj prefill (cols=512).
// Grid (rows), block 32 (1 warp, 16 elems/thread -> 100% register-cached, 1 pass!).
extern "C" __global__ __launch_bounds__(32, 8) void smalltide_qwen4_swiglu_bf16_to_nvfp4_rows(
    uint8_t* __restrict__ q, uint8_t* __restrict__ s, float* __restrict__ o,
    const __nv_bfloat16* __restrict__ g, const __nv_bfloat16* __restrict__ u,
    uint32_t cols
) {
    const uint32_t row = blockIdx.x, tid = threadIdx.x, nblk = cols >> 4;
    if (tid >= nblk) return;
    const size_t base = static_cast<size_t>(row) * cols + (tid << 4);
    const uint4* gv = reinterpret_cast<const uint4*>(g + base);
    const uint4* uv = reinterpret_cast<const uint4*>(u + base);
    uint4 g0 = gv[0], g1 = gv[1], u0 = uv[0], u1 = uv[1];
    const __nv_bfloat162* gb0 = reinterpret_cast<const __nv_bfloat162*>(&g0);
    const __nv_bfloat162* gb1 = reinterpret_cast<const __nv_bfloat162*>(&g1);
    const __nv_bfloat162* ub0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
    const __nv_bfloat162* ub1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
    float sv[16];
    float bmax = 0.0f;
    uint32_t sign = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fg0 = __bfloat1622float2(gb0[i]), fu0 = __bfloat1622float2(ub0[i]);
        float2 fg1 = __bfloat1622float2(gb1[i]), fu1 = __bfloat1622float2(ub1[i]);
        float v0 = (fg0.x / (1.0f + __expf(-fg0.x))) * fu0.x;
        float v1 = (fg0.y / (1.0f + __expf(-fg0.y))) * fu0.y;
        float v2 = (fg1.x / (1.0f + __expf(-fg1.x))) * fu1.x;
        float v3 = (fg1.y / (1.0f + __expf(-fg1.y))) * fu1.y;
        sv[2 * i] = v0; sv[2 * i + 1] = v1; sv[8 + 2 * i] = v2; sv[8 + 2 * i + 1] = v3;
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        sign |= (__float_as_uint(v0) >> 31) << (2 * i);
        sign |= (__float_as_uint(v1) >> 31) << (2 * i + 1);
        sign |= (__float_as_uint(v2) >> 31) << (8 + 2 * i);
        sign |= (__float_as_uint(v3) >> 31) << (8 + 2 * i + 1);
    }
    float m = bmax;
    #pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
    const float outer = m * (1.0f / 2688.0f);
    if (tid == 0u) o[row] = outer;
    const float inv_outer = outer > 0.0f ? 1.0f / outer : 0.0f;
    uint32_t c6 = st_e4m3_encode_pos(bmax * (1.0f / 6.0f) * inv_outer);
    uint32_t c4 = st_e4m3_encode_pos(bmax * 0.25f * inv_outer);
    float s6 = st_e4m3_decode_pos(c6) * outer, s4 = st_e4m3_decode_pos(c4) * outer;
    float r6 = s6 > 0.0f ? 1.0f / s6 : 0.0f, r4 = s4 > 0.0f ? 1.0f / s4 : 0.0f;
    uint32_t lo6 = 0u, hi6 = 0u, lo4 = 0u, hi4 = 0u;
    float e6 = 0.0f, e4 = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) {
        float ai = fabsf(sv[i]);
        uint32_t sg = ((sign >> i) & 1u) << 3;
        uint32_t k6 = st_e2m1_code(ai * r6), k4 = st_e2m1_code(ai * r4);
        e6 += fabsf(ai - st_e2m1_value(k6) * s6);
        e4 += fabsf(ai - st_e2m1_value(k4) * s4);
        if (i < 8u) { lo6 |= (k6 | sg) << (4u * i); lo4 |= (k4 | sg) << (4u * i); }
        else { hi6 |= (k6 | sg) << (4u * (i - 8u)); hi4 |= (k4 | sg) << (4u * (i - 8u)); }
    }
    bool use4 = e4 < e6;
    uint32_t step = tid >> 2, j0 = (tid & 3u) << 1;
    uint32_t p0 = j0 < 4u ? (j0 << 1) : (((j0 - 4u) << 1) | 1u);
    uint32_t j1 = j0 + 1u;
    uint32_t p1 = j1 < 4u ? (j1 << 1) : (((j1 - 4u) << 1) | 1u);
    uint32_t* qw = reinterpret_cast<uint32_t*>(q + static_cast<size_t>(row) * (cols >> 1)) + (step << 3);
    qw[p0] = use4 ? lo4 : lo6;
    qw[p1] = use4 ? hi4 : hi6;
    s[static_cast<size_t>(row) * nblk + tid] = static_cast<uint8_t>(use4 ? c4 : c6);
}


// Fused GDN RMSNorm-Gated (32 heads x 128 dims = 4096) -> NVFP4 (fragment order) for gdn.out_proj!
// Keeps Wave 15-Stage 2 BF16 prefill (chunk=8192, hk16_ab_packed, v64_short) 100% active!
// Block: 256 (8 warps), SMEM: 16 KiB (float s_row[4096]).
template <bool X_BF16, bool Z_BF16>
__device__ __forceinline__ void st_qwen4_gdn_rmsnorm_gated_nvfp4_impl(
    uint8_t* __restrict__ q, uint8_t* __restrict__ s, float* __restrict__ o,
    const void* __restrict__ x_raw, const void* __restrict__ z_raw,
    const float* __restrict__ weight, uint32_t rows, float eps, uint32_t use_silu
) {
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    __shared__ __align__(16) float s_row[4096];
    __shared__ float s_m[8];

    const float4 wv = __ldg(reinterpret_cast<const float4*>(weight) + lane);
    float amax = 0.0f;
    #pragma unroll
    for (uint32_t it = 0u; it < 4u; ++it) {
        const uint32_t h = wid + it * 8u;
        const size_t off4 = (static_cast<size_t>(r) * 32u + h) * 32u + lane;
        float4 xv;
        if constexpr (X_BF16) {
            uint2 pk = reinterpret_cast<const uint2*>(x_raw)[off4];
            float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pk.x));
            float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pk.y));
            xv = make_float4(a.x, a.y, b.x, b.y);
        } else {
            xv = reinterpret_cast<const float4*>(x_raw)[off4];
        }
        float4 zv;
        if constexpr (Z_BF16) {
            uint2 pk = reinterpret_cast<const uint2*>(z_raw)[off4];
            float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pk.x));
            float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pk.y));
            zv = make_float4(a.x, a.y, b.x, b.y);
        } else {
            zv = reinterpret_cast<const float4*>(z_raw)[off4];
        }
        float sq = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, xv.w * xv.w)));
        #pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);
        auto act = [&](float g) -> float {
            float sg = 1.0f / (1.0f + __expf(-g));
            return use_silu ? (g * sg) : sg;
        };
        float4 y = make_float4(
            xv.x * inv * wv.x * act(zv.x),
            xv.y * inv * wv.y * act(zv.y),
            xv.z * inv * wv.z * act(zv.z),
            xv.w * inv * wv.w * act(zv.w)
        );
        reinterpret_cast<float4*>(s_row)[h * 32u + lane] = y;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w))));
    }
    #pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    if (lane == 0u) s_m[wid] = amax;
    __syncthreads();
    float row_max = 0.0f;
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) row_max = fmaxf(row_max, s_m[w]);
    const float outer = row_max * (1.0f / 2688.0f);
    if (tid == 0u) o[r] = outer;
    const float inv_outer = outer > 0.0f ? 1.0f / outer : 0.0f;

    // 256 threads = 256 block-16 chunks of 4096 elems (1 chunk/thread!)
    const float4* d = reinterpret_cast<const float4*>(s_row + (tid << 4));
    float4 v0 = d[0], v1 = d[1], v2 = d[2], v3 = d[3];
    float sv[16] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
                    v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w};
    float bmax = 0.0f;
    uint32_t sign = 0u;
    #pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) {
        bmax = fmaxf(bmax, fabsf(sv[i]));
        sign |= (__float_as_uint(sv[i]) >> 31) << i;
    }
    uint32_t c6 = st_e4m3_encode_pos(bmax * (1.0f / 6.0f) * inv_outer);
    uint32_t c4 = st_e4m3_encode_pos(bmax * 0.25f * inv_outer);
    float s6 = st_e4m3_decode_pos(c6) * outer, s4 = st_e4m3_decode_pos(c4) * outer;
    float r6 = s6 > 0.0f ? 1.0f / s6 : 0.0f, r4 = s4 > 0.0f ? 1.0f / s4 : 0.0f;
    uint32_t lo6 = 0u, hi6 = 0u, lo4 = 0u, hi4 = 0u;
    float e6 = 0.0f, e4 = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) {
        float ai = fabsf(sv[i]);
        uint32_t sg = ((sign >> i) & 1u) << 3;
        uint32_t k6 = st_e2m1_code(ai * r6), k4 = st_e2m1_code(ai * r4);
        e6 += fabsf(ai - st_e2m1_value(k6) * s6);
        e4 += fabsf(ai - st_e2m1_value(k4) * s4);
        if (i < 8u) { lo6 |= (k6 | sg) << (4u * i); lo4 |= (k4 | sg) << (4u * i); }
        else { hi6 |= (k6 | sg) << (4u * (i - 8u)); hi4 |= (k4 | sg) << (4u * (i - 8u)); }
    }
    bool use4 = e4 < e6;
    uint32_t step = tid >> 2, j0 = (tid & 3u) << 1;
    uint32_t p0 = j0 < 4u ? (j0 << 1) : (((j0 - 4u) << 1) | 1u);
    uint32_t j1 = j0 + 1u;
    uint32_t p1 = j1 < 4u ? (j1 << 1) : (((j1 - 4u) << 1) | 1u);
    uint32_t* qw = reinterpret_cast<uint32_t*>(q + static_cast<size_t>(r) * 2048u) + (step << 3);
    qw[p0] = use4 ? lo4 : lo6;
    qw[p1] = use4 ? hi4 : hi6;
    s[static_cast<size_t>(r) * 256u + tid] = static_cast<uint8_t>(use4 ? c4 : c6);
}

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_qwen4_gdn_rmsnorm_gated_nvfp4_xbf16_zbf16(
    uint8_t* __restrict__ q, uint8_t* __restrict__ s, float* __restrict__ o,
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ z,
    const float* __restrict__ w, uint32_t rows, float eps, uint32_t use_silu
) { st_qwen4_gdn_rmsnorm_gated_nvfp4_impl<true, true>(q, s, o, x, z, w, rows, eps, use_silu); }

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_qwen4_gdn_rmsnorm_gated_nvfp4_xbf16_zf32(
    uint8_t* __restrict__ q, uint8_t* __restrict__ s, float* __restrict__ o,
    const __nv_bfloat16* __restrict__ x, const float* __restrict__ z,
    const float* __restrict__ w, uint32_t rows, float eps, uint32_t use_silu
) { st_qwen4_gdn_rmsnorm_gated_nvfp4_impl<true, false>(q, s, o, x, z, w, rows, eps, use_silu); }

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_qwen4_gdn_rmsnorm_gated_nvfp4_xf32_zbf16(
    uint8_t* __restrict__ q, uint8_t* __restrict__ s, float* __restrict__ o,
    const float* __restrict__ x, const __nv_bfloat16* __restrict__ z,
    const float* __restrict__ w, uint32_t rows, float eps, uint32_t use_silu
) { st_qwen4_gdn_rmsnorm_gated_nvfp4_impl<false, true>(q, s, o, x, z, w, rows, eps, use_silu); }

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_qwen4_gdn_rmsnorm_gated_nvfp4_xf32_zf32(
    uint8_t* __restrict__ q, uint8_t* __restrict__ s, float* __restrict__ o,
    const float* __restrict__ x, const float* __restrict__ z,
    const float* __restrict__ w, uint32_t rows, float eps, uint32_t use_silu
) { st_qwen4_gdn_rmsnorm_gated_nvfp4_impl<false, false>(q, s, o, x, z, w, rows, eps, use_silu); }


// Wave 25C.1: 49,664 B SMEM (2 CTAs/SM on sm_120/sm_121) holding all K=512 (4 super-steps) of
// quantized intermediate activations mq[128, 512] + ms[128, 32] in SMEM across Y=2 (256 cols)
// strips into 8 MiB L2-persisting s32_hot (0-ULP bit-exact with moe_w2_nvf4_atomic_s32_strip).
struct StW2HoldA2CtaSmem {
    uint8_t  ad[4][128 * 64]; // 32,768 B: full K=512 activations
    uint8_t  bd[128 * 64];    //  8,192 B: 1 super-step (64B/row) W2 weights (reused as [16][128] float drain)
    uint32_t as[4][128 * 2];  //  4,096 B: full K=512 activation scales
    uint8_t  bs[128 * 32];    //  4,096 B: full K=512 W2 weight scales
    uint32_t pair[128];       //    512 B: pair indices
};
static_assert(sizeof(StW2HoldA2CtaSmem) == 49664, "StW2HoldA2CtaSmem must be 49664 B");

extern "C" __global__ __launch_bounds__(256, 2) void smalltide_moe_w2_nvf4_atomic_s32_holda(
    int32_t* __restrict__ s32_hot,
    const uint8_t* __restrict__ mq, const uint8_t* __restrict__ ms, const float* __restrict__ mo,
    const uint8_t* __restrict__ pool, const uint32_t* __restrict__ work, const uint32_t* __restrict__ pairs,
    const uint32_t* __restrict__ route, uint64_t slab_stride, uint32_t hidden, uint32_t inter,
    uint32_t y_tile_base, uint32_t strip_cols
) {
    extern __shared__ __align__(16) uint8_t sm_raw[];
    StW2HoldA2CtaSmem& sm = *reinterpret_cast<StW2HoldA2CtaSmem*>(sm_raw);
    const uint32_t wi = blockIdx.x;
    const uint32_t slot = work[wi * 4u], p0 = work[wi * 4u + 1u], np = min(work[wi * 4u + 2u], 128u);
    if (np == 0u) return;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    const uint32_t wr = warp >> 2, wn = warp & 3u;
    const uint32_t rows_used = min(128u, (np + 15u) & ~15u);
    const bool active = (wr * 64u < np);
    const uint32_t n_groups = active ? min(4u, (np + 15u) / 16u - wr * 4u) : 0u;

    if (tid < 128u) sm.pair[tid] = pairs[p0 + min(tid, np - 1u)];
    const size_t wst = inter >> 1, sst = inter >> 4;
    #pragma unroll
    for (uint32_t sp = 0u; sp < 4u; ++sp) {
        for (uint32_t u = tid; u < 512u; u += 256u) {
            uint32_t row = u >> 2, part = (u & 3u) << 4;
            if (row < rows_used) {
                st_cp_async16(&sm.ad[sp][row * 64u + (part ^ ((row & 3u) << 4))],
                              mq + static_cast<size_t>(p0 + min(row, np - 1u)) * wst + sp * 64u + part);
            }
        }
        if (tid < rows_used) {
            st_cp_async8(&sm.as[sp][tid * 2u], ms + static_cast<size_t>(p0 + min(tid, np - 1u)) * sst + sp * 8u);
        }
    }
    st_cp_async_commit();

    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const float osc = hdr->w2_outer_scale * 2048.0f;
    const uint32_t n_yt = strip_cols >> 7;
    (void)mo; (void)hidden;

    st_cp_async_wait(0u);
    __syncthreads();

    for (uint32_t y_slot = 0u; y_slot < n_yt; ++y_slot) {
        const uint32_t n0 = (y_tile_base + y_slot) * 128u;
        const uint32_t local_n0 = y_slot * 128u;
        const uint8_t* w_ptr = slab + hdr->w2_weight_offset + static_cast<size_t>(n0) * wst;
        const uint8_t* ws_ptr = slab + hdr->w2_scale_offset + static_cast<size_t>(n0) * sst;

        for (uint32_t u = tid; u < 512u; u += 256u) {
            uint32_t o2 = u >> 2, p2 = (u & 3u) << 3;
            st_cp_async8(&sm.bs[o2 * 32u + p2], ws_ptr + static_cast<size_t>(o2) * sst + p2);
        }

        float c[4][4][4];
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                c[r][j][0] = c[r][j][1] = c[r][j][2] = c[r][j][3] = 0.0f;

        for (uint32_t sp = 0u; sp < 4u; ++sp) {
            for (uint32_t u = tid; u < 512u; u += 256u) {
                uint32_t out = u >> 2, part = (u & 3u) << 4;
                st_cp_async16(&sm.bd[out * 64u + (part ^ ((out & 3u) << 4))],
                              w_ptr + static_cast<size_t>(out) * wst + sp * 64u + part);
            }
            st_cp_async_commit();
            st_cp_async_wait(0u);
            __syncthreads();
            if (active) {
                #pragma unroll
                for (uint32_t half = 0u; half < 2u; ++half) {
                    const uint32_t st_k = 2u * sp + half;
                    uint32_t b0[4], b1[4], sb[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint32_t out = wn * 32u + 8u * j + g;
                        uint32_t bsw = (out & 3u) << 4;
                        const uint8_t* wrow = &sm.bd[out * 64u];
                        b0[j] = *reinterpret_cast<const uint32_t*>(wrow + ((half * 32u) ^ bsw) + t * 4u);
                        b1[j] = *reinterpret_cast<const uint32_t*>(wrow + ((half * 32u + 16u) ^ bsw) + t * 4u);
                        sb[j] = reinterpret_cast<const uint32_t*>(&sm.bs[out * 32u])[st_k];
                    }
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        if (static_cast<uint32_t>(r) < n_groups) {
                            uint32_t row_lo = wr * 64u + 16u * r + g, row_hi = row_lo + 8u;
                            uint32_t a_off = half * 32u + ((t & 2u) << 3), a_sub = (t & 1u) << 3;
                            unsigned long long lo = *reinterpret_cast<const unsigned long long*>(
                                &sm.ad[sp][row_lo * 64u + (a_off ^ ((row_lo & 3u) << 4)) + a_sub]);
                            unsigned long long hi = *reinterpret_cast<const unsigned long long*>(
                                &sm.ad[sp][row_hi * 64u + (a_off ^ ((row_hi & 3u) << 4)) + a_sub]);
                            uint32_t sa = sm.as[sp][(t == 1u ? row_hi : row_lo) * 2u + half];
                            uint32_t a0 = static_cast<uint32_t>(lo), a2 = static_cast<uint32_t>(lo >> 32);
                            uint32_t a1 = static_cast<uint32_t>(hi), a3 = static_cast<uint32_t>(hi >> 32);
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) st_mma_nvf4(c[r][j], a0, a1, a2, a3, b0[j], b1[j], sa, sb[j]);
                        }
                    }
                }
            }
            __syncthreads();
        }

        float* s_out = reinterpret_cast<float*>(sm.bd);
        const uint32_t col_drain = tid & 127u, rb_drain = tid >> 7;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (uint32_t wp = 0u; wp < 2u; ++wp) {
                if (wp == 1u && np <= 64u) break;
                if (wr == wp) {
                    uint32_t i_lo = wp * 64u + 16u * r + g, i_hi = i_lo + 8u;
                    float s_lo = 0.0f, s_hi = 0.0f;
                    if (i_lo < np) {
                        uint32_t pr = sm.pair[i_lo];
                        s_lo = osc * ((route != nullptr) ? __uint_as_float(route[(pr >> 3) * 16u + 8u + (pr & 7u)]) : 1.0f);
                    }
                    if (i_hi < np) {
                        uint32_t pr = sm.pair[i_hi];
                        s_hi = osc * ((route != nullptr) ? __uint_as_float(route[(pr >> 3) * 16u + 8u + (pr & 7u)]) : 1.0f);
                    }
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint32_t n_loc = wn * 32u + 8u * j + 2u * t;
                        *reinterpret_cast<float2*>(s_out + g * 128u + n_loc) = make_float2(c[r][j][0] * s_lo, c[r][j][1] * s_lo);
                        *reinterpret_cast<float2*>(s_out + (g + 8u) * 128u + n_loc) = make_float2(c[r][j][2] * s_hi, c[r][j][3] * s_hi);
                    }
                }
                __syncthreads();
                for (uint32_t sr = rb_drain; sr < 16u; sr += 2u) {
                    uint32_t i_pair = wp * 64u + 16u * r + sr;
                    if (i_pair < np) {
                        uint32_t tok_r = sm.pair[i_pair] >> 3;
                        float val = fminf(fmaxf(s_out[sr * 128u + col_drain], -200000000.0f), 200000000.0f);
                        int32_t qv = __float2int_rn(val);
                        int32_t* dst = s32_hot + static_cast<size_t>(tok_r) * strip_cols + local_n0 + col_drain;
                        asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n" :: "l"(dst), "r"(qv) : "memory");
                    }
                }
                __syncthreads();
            }
        }
    }
}

#endif // sm_120a


// === WAVE S2B.2: OFFICIAL BLOCK-128 FP8 MOE PREFILL (SM_89+) ===
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
static __device__ __forceinline__ void s2b_mma_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
static __device__ __forceinline__ void s2b_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sa));
}
#endif

// Quantize X [rows, K] BF16 -> X_fp8 [rows, K] + X_sc [rows, K/64] (per-64 float scales, 2x tighter than 1x128!)
// Grid: (ceil(rows * (K/64) / 8), 1, 1), Block: 256 (8 warps = 8 blocks of 64/CTA).
extern "C" __global__ __launch_bounds__(256, 4) void smalltide_qwen4_bf16_to_fp8_b64_rows(
    uint8_t* __restrict__ out_q,
    float* __restrict__ out_sc,
    const uint16_t* __restrict__ in_bf16,
    uint32_t rows,
    uint32_t K
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t nb = K >> 6;
    uint32_t wid = (blockIdx.x * 8u) + (threadIdx.x >> 5);
    uint32_t lane = threadIdx.x & 31u;
    if (wid >= rows * nb) return;
    const uint32_t* src = reinterpret_cast<const uint32_t*>(in_bf16 + static_cast<size_t>(wid) * 64u);
    uint32_t v = src[lane];
    float f0 = __uint_as_float((v & 0xFFFFu) << 16);
    float f1 = __uint_as_float(v & 0xFFFF0000u);
    float amax = fmaxf(fabsf(f0), fabsf(f1));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    float sc = (amax > 1e-12f) ? (amax * (1.0f / 448.0f)) : 1.0f;
    float inv = (amax > 1e-12f) ? (448.0f / amax) : 0.0f;
    if (lane == 0u) out_sc[wid] = sc;
    uint16_t q2;
    float s0 = f0 * inv, s1 = f1 * inv;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(q2) : "f"(s0), "f"(s1));
    reinterpret_cast<uint16_t*>(out_q + static_cast<size_t>(wid) * 64u)[lane] = q2;
#endif
}

struct StFp8B128MoeSmem {
    uint8_t  sa[2][128 * 64]; // 16,384 B
    uint8_t  sb[2][128 * 64]; // 16,384 B
    float    as[2][128];      //  1,024 B
    float    bs[2][128];      //  1,024 B
    uint32_t pair[128];       //    512 B
}; // 35,328 B -> 2 CTAs/SM, STACK:0!

template <bool IS_W13>
__device__ __forceinline__ void st_fp8_b128_staged_gemm(
    float acc[4][4][4],
    StFp8B128MoeSmem& sm,
    const uint8_t* __restrict__ aq, const float* __restrict__ asc, uint32_t K,
    const uint8_t* __restrict__ bq, const float* __restrict__ bsc,
    uint32_t np, uint32_t p0
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    const uint32_t wr = warp >> 2, wn = warp & 3u;
    const uint32_t n_tiles = K >> 6;
    const uint32_t s_a_stride = K >> 6;
    const uint32_t s_b_stride = K >> 7;

    #pragma unroll
    for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[r][j][0] = acc[r][j][1] = acc[r][j][2] = acc[r][j][3] = 0.0f;

    const uint32_t r0_ld = tid >> 2, r1_ld = r0_ld + 64u, c_ld = tid & 3u;
    const uint32_t swz0 = (c_ld ^ (r0_ld & 3u)) << 4;
    const uint32_t swz1 = (c_ld ^ (r1_ld & 3u)) << 4;
    const uint32_t a_row0 = IS_W13 ? (sm.pair[r0_ld] >> 3) : (p0 + min(r0_ld, np - 1u));
    const uint32_t a_row1 = IS_W13 ? (sm.pair[r1_ld] >> 3) : (p0 + min(r1_ld, np - 1u));
    const bool a_v0 = (r0_ld < np), a_v1 = (r1_ld < np);

    auto stage = [&](uint32_t kt, uint32_t stg) {
        const size_t koff = static_cast<size_t>(kt) << 6;
        st_cp_async16_z(sm.sa[stg] + r0_ld * 64u + swz0, aq + static_cast<size_t>(a_row0) * K + koff + (c_ld << 4), a_v0 ? 16u : 0u);
        st_cp_async16_z(sm.sa[stg] + r1_ld * 64u + swz1, aq + static_cast<size_t>(a_row1) * K + koff + (c_ld << 4), a_v1 ? 16u : 0u);
        st_cp_async16(sm.sb[stg] + r0_ld * 64u + swz0, bq + static_cast<size_t>(r0_ld) * K + koff + (c_ld << 4));
        st_cp_async16(sm.sb[stg] + r1_ld * 64u + swz1, bq + static_cast<size_t>(r1_ld) * K + koff + (c_ld << 4));
        st_cp_async_commit();
        if (tid < 128u) {
            uint32_t ar = IS_W13 ? (sm.pair[tid] >> 3) : (p0 + min(tid, np - 1u));
            sm.as[stg][tid] = (tid < np) ? __ldg(asc + static_cast<size_t>(ar) * s_a_stride + kt) : 0.0f;
        } else {
            uint32_t bn = tid - 128u;
            sm.bs[stg][bn] = __ldg(bsc + static_cast<size_t>(bn) * s_b_stride + (kt >> 1));
        }
    };

    stage(0u, 0u);

    const uint32_t a_lane_row = lane & 15u, a_lane_c = lane >> 4;
    const uint32_t b_lane_row = ((lane >> 4) * 8u) + (lane & 7u), b_lane_c = (lane >> 3) & 1u;

    for (uint32_t kt = 0u; kt < n_tiles; ++kt) {
        const uint32_t cur = kt & 1u;
        st_cp_async_wait(0u);
        __syncthreads();
        if (kt + 1u < n_tiles) stage(kt + 1u, cur ^ 1u);

        const uint8_t* sa = sm.sa[cur];
        const uint8_t* sb = sm.sb[cur];
        float as_lo[4], as_hi[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            uint32_t rl = wr * 64u + r * 16u + g;
            as_lo[r] = sm.as[cur][rl];
            as_hi[r] = sm.as[cur][rl + 8u];
        }
        float bs0[4], bs1[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t nloc = wn * 32u + j * 8u + 2u * t;
            bs0[j] = sm.bs[cur][nloc];
            bs1[j] = sm.bs[cur][nloc + 1u];
        }

        uint32_t b0_k0[4], b1_k0[4], b0_k1[4], b1_k1[4];
        #pragma unroll
        for (int jp = 0; jp < 2; ++jp) {
            uint32_t br = wn * 32u + jp * 16u + b_lane_row;
            uint32_t swz = br & 3u;
            s2b_ldmatrix_x4(b0_k0[jp * 2], b1_k0[jp * 2], b0_k0[jp * 2 + 1], b1_k0[jp * 2 + 1],
                            sb + br * 64u + ((b_lane_c ^ swz) << 4));
            s2b_ldmatrix_x4(b0_k1[jp * 2], b1_k1[jp * 2], b0_k1[jp * 2 + 1], b1_k1[jp * 2 + 1],
                            sb + br * 64u + (((2u + b_lane_c) ^ swz) << 4));
        }

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            uint32_t ar = wr * 64u + r * 16u + a_lane_row;
            uint32_t swz = ar & 3u;
            uint32_t a0_k0, a1_k0, a2_k0, a3_k0;
            uint32_t a0_k1, a1_k1, a2_k1, a3_k1;
            s2b_ldmatrix_x4(a0_k0, a1_k0, a2_k0, a3_k0, sa + ar * 64u + ((a_lane_c ^ swz) << 4));
            s2b_ldmatrix_x4(a0_k1, a1_k1, a2_k1, a3_k1, sa + ar * 64u + (((2u + a_lane_c) ^ swz) << 4));
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                s2b_mma_e4m3(t0, t1, t2, t3, a0_k0, a1_k0, a2_k0, a3_k0, b0_k0[j], b1_k0[j]);
                s2b_mma_e4m3(t0, t1, t2, t3, a0_k1, a1_k1, a2_k1, a3_k1, b0_k1[j], b1_k1[j]);
                acc[r][j][0] = fmaf(t0, as_lo[r] * bs0[j], acc[r][j][0]);
                acc[r][j][1] = fmaf(t1, as_lo[r] * bs1[j], acc[r][j][1]);
                acc[r][j][2] = fmaf(t2, as_hi[r] * bs0[j], acc[r][j][2]);
                acc[r][j][3] = fmaf(t3, as_hi[r] * bs1[j], acc[r][j][3]);
            }
        }
    }
#endif
}

// Grid: (inter / 64, n_work, 1) — L2-friendly `(y_blk, wi)` order! Block: 256, SMEM: 35,328 B.
extern "C" __global__ __launch_bounds__(256, 2) void smalltide_moe_w13_fp8_b128_e4m3(
    uint8_t* __restrict__ mid_q,
    float* __restrict__ mid_sc,
    const uint8_t* __restrict__ x_q,
    const float* __restrict__ x_sc,
    const uint8_t* __restrict__ pool,
    const uint32_t* __restrict__ work,
    const uint32_t* __restrict__ pairs,
    uint64_t slab_stride,
    uint32_t hidden,
    uint32_t inter
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    extern __shared__ __align__(16) uint8_t sm_raw[];
    StFp8B128MoeSmem& sm = *reinterpret_cast<StFp8B128MoeSmem*>(sm_raw);
    const uint32_t y_blk = blockIdx.x;
    const uint32_t wi = blockIdx.y;
    const uint32_t slot = work[wi * 4u], p0 = work[wi * 4u + 1u], np = min(work[wi * 4u + 2u], 128u);
    if (np == 0u) return;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    const uint32_t wr = warp >> 2, wn = warp & 3u;
    if (tid < 128u) sm.pair[tid] = pairs[p0 + min(tid, np - 1u)];
    __syncthreads();

    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint32_t n0 = y_blk * 128u;
    const uint8_t* wq = slab + hdr->w13_weight_offset + static_cast<size_t>(n0) * hidden;
    const float*   ws = reinterpret_cast<const float*>(slab + hdr->w13_scale_offset + static_cast<size_t>(n0) * (hidden >> 5));

    float acc[4][4][4];
    st_fp8_b128_staged_gemm<true>(acc, sm, x_q, x_sc, hidden, wq, ws, np, p0);

    __syncthreads();
    float* s_mid = reinterpret_cast<float*>(sm.sa);
    const uint32_t nb_inter = inter >> 6;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        uint32_t sl_lo = wr * 16u + g, sl_hi = sl_lo + 8u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t ic = wn * 16u + j * 4u + t;
            float g0 = acc[r][j][0], u0 = acc[r][j][1];
            float g1 = acc[r][j][2], u1 = acc[r][j][3];
            s_mid[sl_lo * 64u + ic] = (g0 * sigmoid_f32(g0)) * u0;
            s_mid[sl_hi * 64u + ic] = (g1 * sigmoid_f32(g1)) * u1;
        }
        __syncthreads();
        #pragma unroll
        for (uint32_t rr = 0u; rr < 4u; ++rr) {
            uint32_t sr = warp * 4u + rr;
            uint32_t i_pair = (sr < 16u) ? (16u * r + sr) : (64u + 16u * r + (sr - 16u));
            if (i_pair < np) {
                float f0 = s_mid[sr * 64u + lane * 2u + 0u];
                float f1 = s_mid[sr * 64u + lane * 2u + 1u];
                float amax = fmaxf(fabsf(f0), fabsf(f1));
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
                float sc = (amax > 1e-12f) ? (amax * (1.0f / 448.0f)) : 1.0f;
                float inv = (amax > 1e-12f) ? (448.0f / amax) : 0.0f;
                uint32_t out_row = p0 + i_pair;
                if (lane == 0u) mid_sc[static_cast<size_t>(out_row) * nb_inter + y_blk] = sc;
                uint16_t q2;
                float s0 = f0 * inv, s1 = f1 * inv;
                asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(q2) : "f"(s0), "f"(s1));
                reinterpret_cast<uint16_t*>(mid_q + static_cast<size_t>(out_row) * inter + y_blk * 64u)[lane] = q2;
            }
        }
        if (r < 3) __syncthreads();
    }
#endif
}

// Grid: (strip_tiles, n_work, 1) — L2-friendly `(y_slot, wi)` order! Block: 256, SMEM: 35,328 B.
extern "C" __global__ __launch_bounds__(256, 2) void smalltide_moe_w2_fp8_b128_s32_strip(
    int32_t* __restrict__ s32_hot,
    const uint8_t* __restrict__ mid_q,
    const float* __restrict__ mid_sc,
    const uint8_t* __restrict__ pool,
    const uint32_t* __restrict__ work,
    const uint32_t* __restrict__ pairs,
    const uint32_t* __restrict__ route,
    uint64_t slab_stride,
    uint32_t hidden,
    uint32_t inter,
    uint32_t y_tile_base,
    uint32_t strip_cols
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    extern __shared__ __align__(16) uint8_t sm_raw[];
    StFp8B128MoeSmem& sm = *reinterpret_cast<StFp8B128MoeSmem*>(sm_raw);
    const uint32_t y_slot = blockIdx.x;
    const uint32_t wi = blockIdx.y;
    const uint32_t y_tile = y_tile_base + y_slot;
    const uint32_t slot = work[wi * 4u], p0 = work[wi * 4u + 1u], np = min(work[wi * 4u + 2u], 128u);
    if (np == 0u) return;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    const uint32_t wr = warp >> 2, wn = warp & 3u;
    if (tid < 128u) sm.pair[tid] = pairs[p0 + min(tid, np - 1u)];
    __syncthreads();

    const uint8_t* slab = pool + static_cast<size_t>(slot) * slab_stride;
    const ExpertSlabHeaderGpu* hdr = reinterpret_cast<const ExpertSlabHeaderGpu*>(slab);
    const uint32_t n0 = y_tile * 128u;
    const uint32_t local_n0 = y_slot * 128u;
    const uint8_t* wq = slab + hdr->w2_weight_offset + static_cast<size_t>(n0) * inter;
    const float*   ws = reinterpret_cast<const float*>(slab + hdr->w2_scale_offset + static_cast<size_t>(n0) * (inter >> 5));
    (void)hidden;

    float acc[4][4][4];
    st_fp8_b128_staged_gemm<false>(acc, sm, mid_q, mid_sc, inter, wq, ws, np, p0);

    __syncthreads();
    float* s_out = reinterpret_cast<float*>(sm.sa);
    const uint32_t col_drain = tid & 127u;
    const uint32_t rb_drain = tid >> 7;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        uint32_t i_lo = wr * 64u + 16u * r + g, i_hi = i_lo + 8u;
        uint32_t sl_lo = wr * 16u + g, sl_hi = sl_lo + 8u;
        float s_lo = 0.0f, s_hi = 0.0f;
        if (i_lo < np) {
            uint32_t pr = sm.pair[i_lo];
            s_lo = 32768.0f * ((route != nullptr) ? __uint_as_float(route[(pr >> 3) * 16u + 8u + (pr & 7u)]) : 1.0f);
        }
        if (i_hi < np) {
            uint32_t pr = sm.pair[i_hi];
            s_hi = 32768.0f * ((route != nullptr) ? __uint_as_float(route[(pr >> 3) * 16u + 8u + (pr & 7u)]) : 1.0f);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t n_loc = wn * 32u + 8u * j + 2u * t;
            *reinterpret_cast<float2*>(s_out + sl_lo * 128u + n_loc) = make_float2(acc[r][j][0] * s_lo, acc[r][j][1] * s_lo);
            *reinterpret_cast<float2*>(s_out + sl_hi * 128u + n_loc) = make_float2(acc[r][j][2] * s_hi, acc[r][j][3] * s_hi);
        }
        __syncthreads();
        for (uint32_t sr = rb_drain; sr < 32u; sr += 2u) {
            uint32_t i_pair = (sr < 16u) ? (16u * r + sr) : (64u + 16u * r + (sr - 16u));
            if (i_pair < np) {
                uint32_t tok_r = sm.pair[i_pair] >> 3;
                float val = fminf(fmaxf(s_out[sr * 128u + col_drain], -200000000.0f), 200000000.0f);
                int32_t qv = __float2int_rn(val);
                int32_t* dst = s32_hot + static_cast<size_t>(tok_r) * strip_cols + local_n0 + col_drain;
                asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n" :: "l"(dst), "r"(qv) : "memory");
            }
        }
        if (r < 3) __syncthreads();
    }
#endif
}
