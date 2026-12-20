// Microbenchmark for smalltide_qwen4_doorbell_publish_f32 (HIP, gfx1200).
// Variants are generated copies of the production kernel (see gen script in
// bench history / docs): relaxed release, plain store, no-quantize.
// Build: hipcc --offload-arch=gfx1200 -O3 -ffast-math bench/rdna4/publish_bench.hip -o publish_bench.exe
#include "../../crates/smalltide-backend-hip/kernels/core_ops.hip"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <string>

extern "C" __global__ void pub_relaxed(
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
        *reinterpret_cast<uint32_t*>(slot + 16u) = mc;
        *reinterpret_cast<uint32_t*>(slot + 20u) = rows;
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
        __syncthreads();
    }

    if (tid == 0u) {
        __hip_atomic_store(reinterpret_cast<uint64_t*>(slot + 0u), s_seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}


extern "C" __global__ void pub_plain(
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
        *reinterpret_cast<uint32_t*>(slot + 16u) = mc;
        *reinterpret_cast<uint32_t*>(slot + 20u) = rows;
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
        __syncthreads();
    }

    if (tid == 0u) {
        *reinterpret_cast<uint64_t*>(slot + 0u) = s_seq;
    }
}


extern "C" __global__ void pub_noquant(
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
        *reinterpret_cast<uint32_t*>(slot + 16u) = mc;
        *reinterpret_cast<uint32_t*>(slot + 20u) = rows;
        // Mirror miss_count into VRAM (same `desc+4092` word the fused router path uses)
        // so `doorbell_wait_scatter` can exit on zero-miss layers with ZERO PCIe reads,
        // also on the unfused/single-row path. Written unconditionally every layer/step.
        if (d_mc_vram != nullptr) *d_mc_vram = mc;
        s_miss_cnt = mc;
        s_n_act = n_act;
    }
    __syncthreads();

    uint32_t mc = s_miss_cnt;
    if (mc > 0u && false) {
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
        __syncthreads();
    }

    if (tid == 0u) {
        __hip_atomic_store(reinterpret_cast<uint64_t*>(slot + 0u), s_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}


int main() {
    const uint32_t HIDDEN = 2048;
    const size_t RING_BYTES = 64 + 545344; // header + 1 layer slot
    hipSetDevice(0);

    void* hring = nullptr;
    auto er = hipHostMalloc(&hring, RING_BYTES, 0x1 | 0x2 | 0x40000000);
    if (er != hipSuccess || !hring) { printf("hipHostMalloc coherent failed: %s (trying mapped)\n", hipGetErrorString(er));
        er = hipHostMalloc(&hring, RING_BYTES, 0x1 | 0x2);
        if (er != hipSuccess) { printf("hipHostMalloc failed: %s\n", hipGetErrorString(er)); return 1; }
    }
    memset(hring, 0, RING_BYTES);
    *reinterpret_cast<uint64_t*>(hring) = 7; // active seq read by kernel when step_seq=0
    uint8_t* dring = nullptr;
    er = hipHostGetDevicePointer((void**)&dring, hring, 0);
    if (er != hipSuccess) { printf("getDevPtr failed: %s\n", hipGetErrorString(er)); return 1; }

    uint32_t* dslot = nullptr; hipMalloc(&dslot, 256 * 4);
    std::vector<uint32_t> slot(256, 5u);
    for (uint32_t e = 100; e < 108; ++e) slot[e] = 0xFFFFFFFFu; // miss experts 100..107
    hipMemcpy(dslot, slot.data(), 1024, hipMemcpyHostToDevice);

    float* dx = nullptr; hipMalloc(&dx, 8 * HIDDEN * 4);
    std::vector<float> x(8 * HIDDEN);
    srand(31);
    for (auto& v : x) v = ((float)rand() / RAND_MAX - 0.5f) * 0.02f;
    hipMemcpy(dx, x.data(), x.size()*4, hipMemcpyHostToDevice);
    uint32_t* dmc = nullptr; hipMalloc(&dmc, 4);

    auto make_route = [&](uint32_t rows, uint32_t first_expert) {
        uint32_t* d = nullptr; hipMalloc(&d, (size_t)rows * 16 * 4);
        std::vector<uint32_t> r((size_t)rows * 16, 0);
        for (uint32_t i = 0; i < rows * 8; ++i) {
            r[i] = first_expert + (i % 8);
            r[rows * 8 + i] = 0x3DCCCCCDu; // 0.1f bits (weights region offset differs; kernel reads r*16+8+k)
        }
        // Fix layout: kernel reads route[r*16+k] ids and route[r*16+8+k] weights.
        for (uint32_t rr = 0; rr < rows; ++rr)
            for (uint32_t k = 0; k < 8; ++k) r[rr * 16 + 8 + k] = 0x3DCCCCCDu;
        hipMemcpy(d, r.data(), r.size()*4, hipMemcpyHostToDevice);
        return d;
    };

    struct Case { const char* name; uint32_t rows; uint32_t first_expert; bool one_miss; };
    std::vector<Case> cases = {
        {"rows1_nomiss", 1, 10, false}, {"rows1_miss1", 1, 10, true}, {"rows1_miss8", 1, 100, false},
        {"rows8_nomiss", 8, 10, false}, {"rows8_mixed", 8, 98, false},
    };
    // miss8 case uses experts 100..107 (all miss); adjust: first_expert=100 gives ids 100..107 for rows1 (8 ids).
    struct Var { const char* name; int kind; };
    std::vector<Var> vars = {{"production",0},{"relaxed",1},{"plain",2},{"noquant",3}};

    printf("case,variant,median_us\n");
    for (auto& c : cases) {
        uint32_t* dr = make_route(c.rows, c.first_expert);
        if (c.one_miss) {
            // Exactly one miss (expert 100) + seven resident experts.
            std::vector<uint32_t> r(16, 0);
            r[0] = 100;
            for (uint32_t k = 1; k < 8; ++k) r[k] = 9 + k;
            for (uint32_t k = 0; k < 8; ++k) r[8 + k] = 0x3DCCCCCDu;
            hipMemcpy(dr, r.data(), r.size()*4, hipMemcpyHostToDevice);
        }
        auto launch = [&](const Var& var) {
            if (var.kind == 0) smalltide_qwen4_doorbell_publish_f32<<<1,256,0,0>>>(dring, dr, dslot, dx, 0, c.rows, HIDDEN, 0, dmc);
            else if (var.kind == 1) pub_relaxed<<<1,256,0,0>>>(dring, dr, dslot, dx, 0, c.rows, HIDDEN, 0, dmc);
            else if (var.kind == 2) pub_plain<<<1,256,0,0>>>(dring, dr, dslot, dx, 0, c.rows, HIDDEN, 0, dmc);
            else pub_noquant<<<1,256,0,0>>>(dring, dr, dslot, dx, 0, c.rows, HIDDEN, 0, dmc);
        };
        for (auto& var : vars) {
            launch(var); hipDeviceSynchronize();
            auto err = hipGetLastError();
            if (err != hipSuccess) { printf("%s %s LAUNCH_FAIL %s\n", c.name, var.name, hipGetErrorString(err)); return 1; }
            std::vector<float> times;
            hipEvent_t a,b; hipEventCreate(&a); hipEventCreate(&b);
            const int ITERS = 1000;
            for (int rep = 0; rep < 7; ++rep) {
                hipEventRecord(a,0);
                for (int i=0;i<ITERS;++i) launch(var);
                hipEventRecord(b,0); hipEventSynchronize(b);
                float ms; hipEventElapsedTime(&ms,a,b); times.push_back(ms*1000.0f/ITERS);
            }
            std::sort(times.begin(), times.end());
            printf("%s,%s,%.2f\n", c.name, var.name, times[times.size()/2]);
            fflush(stdout);
        }
        hipFree(dr);
    }
    // Show resulting mc from last case (sanity, production semantics).
    uint32_t hmc = 0xdeadbeef; hipMemcpy(&hmc, dmc, 4, hipMemcpyDeviceToHost);
    printf("last_mc=%u\n", hmc);
    return 0;
}
