// SmallTide CUDA Compatibility & Blackwell Tensor Core Layer (sm_120 / RTX 5070 Ti & sm_89).
//
// Provides native CUDA / PTX equivalents for all SmallTide RDNA 4 Wave32 primitives:
//   1. Warp primitives (`wave32_sum`, `wave32_max`, `st_wave_barrier`, `st_spin_sleep`)
//   2. Hardware FP8 E4M3FN unpack (`cvt.rn.f16x2.e4m3x2`) & exact software encoder
//   3. NVFP4 E2M1 LUT unpack via `__byte_perm` (`e2m1x8`) & UE8M0 / BF16 helpers
//   4. K8/V4 (`KvV4Scale`) asymmetric INT4 KV pack/unpack
//   5. System-scope acquire/release atomics (`ld.acquire.sys`, `st.release.sys`, `fence.acq_rel.sys`)
//   6. Native Tensor Core PTX `mma.sync.aligned.m16n8k16` (f16 & bf16 -> f32 accumulate)

#pragma once

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

#ifndef SMALLTIDE_NC_PTR_BATCH8_DEFINED
#define SMALLTIDE_NC_PTR_BATCH8_DEFINED
struct NcPtrBatch8 {
    uint64_t ptr[8];
};
#endif

#ifndef SMALLTIDE_NC_U32_BATCH8_DEFINED
#define SMALLTIDE_NC_U32_BATCH8_DEFINED
struct NcU32Batch8 {
    uint32_t v[8];
};
#endif

// Constant-index selectors prevent nvcc/ptxas from spilling by-value param structs to local stack!
__device__ __forceinline__ uint64_t nc_ptr_batch8_at(const NcPtrBatch8& a, uint32_t b) {
    switch (b) {
        case 0u: return a.ptr[0];
        case 1u: return a.ptr[1];
        case 2u: return a.ptr[2];
        case 3u: return a.ptr[3];
        case 4u: return a.ptr[4];
        case 5u: return a.ptr[5];
        case 6u: return a.ptr[6];
        default: return a.ptr[7];
    }
}

__device__ __forceinline__ uint32_t nc_u32_batch8_at(const NcU32Batch8& a, uint32_t b) {
    switch (b) {
        case 0u: return a.v[0];
        case 1u: return a.v[1];
        case 2u: return a.v[2];
        case 3u: return a.v[3];
        case 4u: return a.v[4];
        case 5u: return a.v[5];
        case 6u: return a.v[6];
        default: return a.v[7];
    }
}

// ---------------------------------------------------------------------------
// 1. Warp primitives (warpSize == 32 matches RDNA 4 Wave32)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void st_wave_barrier() {
    __syncwarp(0xFFFFFFFFu);
}

__device__ __forceinline__ void st_spin_sleep() {
#if __CUDA_ARCH__ >= 700
    __nanosleep(500);
#endif
}

// Hopper/Blackwell (`sm_90+`) Programmatic Dependent Launch (PDL) barriers.
// `st_pdl_wait()` pauses until all upstream kernels on programmatic graph edges have
// completed and flushed global writes; read-only static weight prefetches may safely
// execute BEFORE `st_pdl_wait()` to overlap DRAM latency with upstream tail drain.
__device__ __forceinline__ void st_pdl_wait() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void st_pdl_launch_dependents() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// Coherent global loads for dynamic activations written by upstream PDL kernels.
// Unlike `__ldg` (`.CONSTANT` / `ld.global.nc`), `asm volatile` CANNOT be hoisted above
// `st_pdl_wait()` (`asm volatile("griddepcontrol.wait;" ::: "memory")`), while omitting
// the redundant `"memory"` clobber lets ptxas pipeline static weight loads freely!
__device__ __forceinline__ float4 st_ld_pdl_f4(const float4* p) {
    float4 v;
    asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p));
    return v;
}
__device__ __forceinline__ float st_ld_pdl_f32(const float* p) {
    float v;
    asm volatile("ld.global.f32 %0, [%1];"
                 : "=f"(v)
                 : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t st_ld_pdl_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.u32 %0, [%1];"
                 : "=r"(v)
                 : "l"(p)
                 : "memory");
    return v;
}
__device__ __forceinline__ unsigned long long st_ld_pdl_u64(const unsigned long long* p) {
    unsigned long long v;
    asm volatile("ld.global.u64 %0, [%1];"
                 : "=l"(v)
                 : "l"(p)
                 : "memory");
    return v;
}

// Non-allocating streaming global loads/stores (sm_80+: Ampere/Ada/Blackwell).
// Prevents streaming large weight matrices or 48 MiB recurrent states from evicting hot L1/L2 lines.
__device__ __forceinline__ uint32_t st_ld_noalloc_u32(const uint32_t* p) {
#if __CUDA_ARCH__ >= 800
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ uint32_t st_ld_efl2_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    uint32_t v;
    asm("ld.global.nc.L1::evict_first.L2::128B.L2::cache_hint.u32 %0, [%1], %2;"
        : "=r"(v) : "l"(p), "l"(policy));
    return v;
#elif __CUDA_ARCH__ >= 800
    uint32_t v;
    asm("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ uint2 st_ld_noalloc_u2(const uint2* p) {
#if __CUDA_ARCH__ >= 800
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ uint4 st_ld_noalloc_u4(const uint4* p) {
#if __CUDA_ARCH__ >= 800
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
#else
    return __ldg(p);
#endif
}

// L2-streaming global load (`L1::evict_first` + `L2::evict_first` via `createpolicy` cache hint)
// for massive one-shot matrices like `lm_head` (~805 MiB) so they do not evict hot trunk weights,
// active MoE experts, or KV cache from the 24 MB L2 on GB10 / Ada / Blackwell GPUs.
__device__ __forceinline__ uint4 st_ld_l2_evict_u4(const uint4* p) {
#if __CUDA_ARCH__ >= 800
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    uint4 v;
    asm volatile("ld.global.nc.L1::evict_first.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "l"(policy));
    return v;
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ uint32_t st_ld_l2_evict_u32(const uint32_t* p) {
#if __CUDA_ARCH__ >= 800
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    uint32_t v;
    asm volatile("ld.global.nc.L1::evict_first.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v)
                 : "l"(p), "l"(policy));
    return v;
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ float4 st_ld_cs_f4(const float4* p) {
#if __CUDA_ARCH__ >= 700
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
#else
    return *p;
#endif
}

__device__ __forceinline__ void st_st_cs_f4(float4* p, float4 v) {
#if __CUDA_ARCH__ >= 700
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
#else
    *p = v;
#endif
}

__device__ __forceinline__ void st_st_cs_u2(uint2* p, uint2 v) {
#if __CUDA_ARCH__ >= 700
    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};"
                 :: "l"(p), "r"(v.x), "r"(v.y) : "memory");
#else
    *p = v;
#endif
}

// Wave 12A.1: Guarded 256-bit PTX load/store primitives (sm_120+ & CUDA 12.9+, 2x128b fallback).
// `st_ld_nc_efl2_256b_256`: READ-ONLY weights/KV only (NEVER use on dynamic PDL-race pointers!).
__device__ __forceinline__ void st_ld_nc_efl2_256b_256(const void* ptr, uint4& lo, uint4& hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9))
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    asm("ld.global.nc.L1::evict_first.L2::256B.L2::cache_hint.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8], %9;"
        : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
          "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
        : "l"(ptr), "l"(policy));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    asm("ld.global.nc.L1::evict_first.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w) : "l"(ptr), "l"(policy));
    asm("ld.global.nc.L1::evict_first.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
        : "l"(static_cast<const uint8_t*>(ptr) + 16), "l"(policy));
#else
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w) : "l"(ptr));
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
        : "l"(static_cast<const uint8_t*>(ptr) + 16));
#endif
}

// L2-CACHING (NO evict_first!) 256-bit read-only load with L2::256B prefetch hint for shared KV cache gathers.
// Keeps hot shared KV pages resident in L2 across queries in sparse QSA prefill & batched verify!
__device__ __forceinline__ void st_ld_nc_l2_256b_256(const void* ptr, uint4& lo, uint4& hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9))
    asm("ld.global.nc.L2::256B.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
          "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
        : "l"(ptr));
#else
    lo = __ldg(reinterpret_cast<const uint4*>(ptr));
    hi = __ldg(reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(ptr) + 16));
#endif
}

// Coherent (non-.nc) 256-bit evict-first load for R+W dynamic state (GDN SSM, HC hyper_bf16).
__device__ __forceinline__ void st_ld_efl2_256b_256(const void* ptr, uint4& lo, uint4& hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9))
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    asm("ld.global.L1::evict_first.L2::256B.L2::cache_hint.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8], %9;"
        : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
          "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
        : "l"(ptr), "l"(policy));
#else
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w) : "l"(ptr));
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
        : "l"(static_cast<const uint8_t*>(ptr) + 16));
#endif
}

// Single-instruction 256-bit streaming store (`STG.E.EF.ENL2.256` on sm_120+ CUDA 12.9+).
// Requires 32-byte aligned `ptr`!
__device__ __forceinline__ void st_st_cs_256(void* ptr, uint4 lo, uint4 hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9))
    asm volatile("st.global.cs.v8.u32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
        :: "l"(ptr),
           "r"(lo.x), "r"(lo.y), "r"(lo.z), "r"(lo.w),
           "r"(hi.x), "r"(hi.y), "r"(hi.z), "r"(hi.w)
        : "memory");
#else
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
        :: "l"(ptr), "r"(lo.x), "r"(lo.y), "r"(lo.z), "r"(lo.w) : "memory");
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
        :: "l"(static_cast<uint8_t*>(ptr) + 16), "r"(hi.x), "r"(hi.y), "r"(hi.z), "r"(hi.w) : "memory");
#endif
}

__device__ __forceinline__ float wave32_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float wave32_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}

__device__ __forceinline__ float wave32_min(float v) {
    v = fminf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
    v = fminf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
    v = fminf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = fminf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fminf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}

// ---------------------------------------------------------------------------
// 2. System-scope coherent memory ops for CPU<->GPU rescue handoff
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t st_sys_load_acquire(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint32_t st_sys_load_relaxed(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.relaxed.sys.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void st_sys_store_release(uint32_t* p, uint32_t v) {
    asm volatile("st.release.sys.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void st_sys_store_relaxed(uint32_t* p, uint32_t v) {
    asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void st_sys_fence_acq_rel() {
    asm volatile("fence.acq_rel.sys;" ::: "memory");
}

// ---------------------------------------------------------------------------
// 3. Low-Precision Decoders & Encoders (FP4 E2M1, FP8 E4M3FN, UE8M0, BF16)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float decode_fp4_e2m1(uint32_t nibble) {
    float v = static_cast<float>((0xC8643210u >> ((nibble & 7u) << 2)) & 0xFu) * 0.5f;
    return (nibble & 8u) ? -v : v;
}

__device__ __forceinline__ uint32_t decode_fp8x2_half2_bits(uint16_t packed2) {
#if __CUDA_ARCH__ >= 890
    uint32_t out;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(packed2));
    return out;
#else
    // Fast branchless bit-exact FP8 E4M3FN x2 -> FP16 x2 for Ampere (sm_80 / sm_86).
    // Shifting (b & 0x7F) << 7 places FP8 exp[6:3] into FP16 exp[13:10] and mant[2:0] into
    // FP16 mant[9:7], producing exact value * 2^-8 for all 254 finite values (normal & subnormal);
    // multiplying by half2(256.0, 256.0) restores the exact IEEE-754 value in 5 instructions total!
    uint32_t p = __byte_perm(static_cast<uint32_t>(packed2), 0u, 0x4140u);
    uint32_t raw = ((p & 0x00800080u) << 8) | ((p & 0x007F007Fu) << 7);
    const uint32_t k256_u = 0x5C005C00u; // half2(256.0f, 256.0f)
    half2 res = __hmul2(*reinterpret_cast<const half2*>(&raw), *reinterpret_cast<const half2*>(&k256_u));
    return *reinterpret_cast<const uint32_t*>(&res);
#endif
}

__device__ __forceinline__ half2 decode_fp8x2_half2(uint16_t packed2) {
    uint32_t out = decode_fp8x2_half2_bits(packed2);
    return *reinterpret_cast<const half2*>(&out);
}

__device__ __forceinline__ float decode_fp8_e4m3fn(uint32_t b) {
    half2 h = decode_fp8x2_half2(static_cast<uint16_t>(b & 0xFFu));
    return __low2float(h);
}

__device__ __forceinline__ float4 decode_fp8x4(uint32_t w) {
    half2 lo = decode_fp8x2_half2(static_cast<uint16_t>(w & 0xFFFFu));
    half2 hi = decode_fp8x2_half2(static_cast<uint16_t>(w >> 16));
    float2 f0 = __half22float2(lo);
    float2 f1 = __half22float2(hi);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ uint8_t encode_fp8_e4m3fn(float x) {
    uint32_t sign = (x < 0.0f) ? 0x80u : 0x00u;
    float ax = fabsf(x);
    if (ax == 0.0f) return static_cast<uint8_t>(sign);
    if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    if (ax < (1.0f / 64.0f)) {
        uint32_t m = static_cast<uint32_t>(rintf(ax * 512.0f));
        return static_cast<uint8_t>(sign | ((m >= 8u) ? 0x08u : m));
    }
    uint32_t bits = __float_as_uint(ax);
    int f32_exp = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    uint32_t f32_mant = bits & 0x007FFFFFu;
    uint32_t exp_field = static_cast<uint32_t>(f32_exp + 7);
    uint32_t top3 = f32_mant >> 20;
    uint32_t rem = f32_mant & 0x000FFFFFu;
    uint32_t round_up = (rem > 0x00080000u || (rem == 0x00080000u && (top3 & 1u))) ? 1u : 0u;
    uint32_t mant_field = top3 + round_up;
    if (mant_field == 8u) {
        mant_field = 0u;
        exp_field += 1u;
    }
    if (exp_field >= 15u && mant_field >= 7u) return static_cast<uint8_t>(sign | 0x7Eu);
    return static_cast<uint8_t>(sign | ((exp_field << 3) | mant_field));
}

__device__ __forceinline__ float4 decode_bf16x4(uint2 w) {
    return make_float4(
        __uint_as_float((w.x & 0xFFFFu) << 16),
        __uint_as_float(w.x & 0xFFFF0000u),
        __uint_as_float((w.y & 0xFFFFu) << 16),
        __uint_as_float(w.y & 0xFFFF0000u)
    );
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float f) {
    uint32_t b = __float_as_uint(f);
    b += 0x7FFFu + ((b >> 16) & 1u);
    return static_cast<uint16_t>(b >> 16);
}

__device__ __forceinline__ uint32_t pack_bf16x2_rne(float a, float b) {
    return static_cast<uint32_t>(f32_to_bf16_rne(a)) | (static_cast<uint32_t>(f32_to_bf16_rne(b)) << 16);
}

__device__ __forceinline__ uint32_t pack_f16x2_rn(float a, float b) {
    half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ float decode_ue8m0(uint32_t e) {
    if (e == 0u || e == 255u) return 0.0f;
    return __uint_as_float(e << 23);
}

// 8 E2M1 nibbles of one uint32 -> floats (ev = even nibbles 0,2,4,6; od = odd nibbles 1,3,5,7).
// On Blackwell (sm_120a), uses 4 native hardware `cvt.rn.f16x2.e2m1x2` instructions.
__device__ __forceinline__ void e2m1x8(uint32_t w, float4& ev, float4& od) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_SPECIFIC__)
    uint32_t h0, h1, h2, h3;
    asm("{ .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3) : "r"(w));
    float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&h0));
    float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&h1));
    float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&h2));
    float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&h3));
    ev = make_float4(f0.x, f1.x, f2.x, f3.x);
    od = make_float4(f0.y, f1.y, f2.y, f3.y);
#else
    const uint32_t LUT_LO = 0x3C383000u, LUT_HI = 0x4C484440u;
    uint32_t lo = w & 0x0F0F0F0Fu;
    uint32_t hi = (w >> 4) & 0x0F0F0F0Fu;
    uint32_t m_lo = lo & 0x07070707u;
    uint32_t t_lo = (m_lo | (m_lo >> 4)) & 0x00FF00FFu;
    uint32_t slo = t_lo | (t_lo >> 8);
    uint32_t m_hi = hi & 0x07070707u;
    uint32_t t_hi = (m_hi | (m_hi >> 4)) & 0x00FF00FFu;
    uint32_t shi = t_hi | (t_hi >> 8);
    uint32_t c_lo = __byte_perm(LUT_LO, LUT_HI, slo) | ((lo & 0x08080808u) << 4);
    uint32_t c_hi = __byte_perm(LUT_LO, LUT_HI, shi) | ((hi & 0x08080808u) << 4);
    ev = decode_fp8x4(c_lo);
    od = decode_fp8x4(c_hi);
#endif
}

// 8 consecutive E2M1 nibbles (1 uint32) -> 4 packed f16x2 scaled by half2 `hs`.
// NVFP4 scales are FP8 E4M3FN in [0, 448], exact in FP16 with >16x headroom against subnormal/overflow.
__device__ __forceinline__ void e2m1x8_to_f16x2_scaled(
    uint32_t w32, half2 hs,
    uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3
) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_SPECIFIC__)
    uint32_t h0, h1, h2, h3;
    asm("{ .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3) : "r"(w32));
    half2 r0 = __hmul2(*reinterpret_cast<const half2*>(&h0), hs);
    half2 r1 = __hmul2(*reinterpret_cast<const half2*>(&h1), hs);
    half2 r2 = __hmul2(*reinterpret_cast<const half2*>(&h2), hs);
    half2 r3 = __hmul2(*reinterpret_cast<const half2*>(&h3), hs);
    p0 = *reinterpret_cast<const uint32_t*>(&r0);
    p1 = *reinterpret_cast<const uint32_t*>(&r1);
    p2 = *reinterpret_cast<const uint32_t*>(&r2);
    p3 = *reinterpret_cast<const uint32_t*>(&r3);
#else
    auto dec4 = [&](uint16_t w16, uint32_t& o0, uint32_t& o1) {
        const uint32_t LUT_LO = 0x3C383000u, LUT_HI = 0x4C484440u;
        uint32_t n0 = w16 & 0xFu;
        uint32_t n1 = (w16 >> 4) & 0xFu;
        uint32_t n2 = (w16 >> 8) & 0xFu;
        uint32_t n3 = (w16 >> 12) & 0xFu;
        uint32_t sel = (n0 & 7u) | ((n1 & 7u) << 4) | ((n2 & 7u) << 8) | ((n3 & 7u) << 12);
        uint32_t signs = ((n0 & 8u) << 4) | ((n1 & 8u) << 12) | ((n2 & 8u) << 20) | ((n3 & 8u) << 28);
        uint32_t fp8x4 = __byte_perm(LUT_LO, LUT_HI, sel) | signs;
        half2 a0 = __hmul2(decode_fp8x2_half2(static_cast<uint16_t>(fp8x4 & 0xFFFFu)), hs);
        half2 a1 = __hmul2(decode_fp8x2_half2(static_cast<uint16_t>(fp8x4 >> 16)), hs);
        o0 = *reinterpret_cast<const uint32_t*>(&a0);
        o1 = *reinterpret_cast<const uint32_t*>(&a1);
    };
    dec4(static_cast<uint16_t>(w32 & 0xFFFFu), p0, p1);
    dec4(static_cast<uint16_t>(w32 >> 16), p2, p3);
#endif
}

// 4 consecutive E2M1 nibbles (2 bytes in low 16 bits of `w16`) -> two packed f16x2 scaled by `s`.
__device__ __forceinline__ void e2m1x4_to_f16x2_pair(uint16_t w16, float s, uint32_t& p0, uint32_t& p1) {
    half2 hs = __float2half2_rn(s);
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_SPECIFIC__)
    uint32_t h0, h1;
    asm("{ .reg .b8 b0, b1;\n"
        "  mov.b16 {b0, b1}, %2;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1; }\n"
        : "=r"(h0), "=r"(h1) : "h"(w16));
    half2 r0 = __hmul2(*reinterpret_cast<const half2*>(&h0), hs);
    half2 r1 = __hmul2(*reinterpret_cast<const half2*>(&h1), hs);
    p0 = *reinterpret_cast<const uint32_t*>(&r0);
    p1 = *reinterpret_cast<const uint32_t*>(&r1);
#else
    const uint32_t LUT_LO = 0x3C383000u, LUT_HI = 0x4C484440u;
    uint32_t n0 = w16 & 0xFu;
    uint32_t n1 = (w16 >> 4) & 0xFu;
    uint32_t n2 = (w16 >> 8) & 0xFu;
    uint32_t n3 = (w16 >> 12) & 0xFu;
    uint32_t sel = (n0 & 7u) | ((n1 & 7u) << 4) | ((n2 & 7u) << 8) | ((n3 & 7u) << 12);
    uint32_t signs = ((n0 & 8u) << 4) | ((n1 & 8u) << 12) | ((n2 & 8u) << 20) | ((n3 & 8u) << 28);
    uint32_t fp8x4 = __byte_perm(LUT_LO, LUT_HI, sel) | signs;
    half2 r0 = __hmul2(decode_fp8x2_half2(static_cast<uint16_t>(fp8x4 & 0xFFFFu)), hs);
    half2 r1 = __hmul2(decode_fp8x2_half2(static_cast<uint16_t>(fp8x4 >> 16)), hs);
    p0 = *reinterpret_cast<const uint32_t*>(&r0);
    p1 = *reinterpret_cast<const uint32_t*>(&r1);
#endif
}

// ---------------------------------------------------------------------------
// 4. K8 / V4 Asymmetric INT4 KV Cache Helpers + Paged KV Addressing
// ---------------------------------------------------------------------------
struct KvV4Scale {
    __half lo;
    __half sc;
};

__device__ __forceinline__ void kv_store_v_q4(
    uint8_t* __restrict__ v_cache,
    float* __restrict__ v_scales,
    size_t si,
    uint32_t d,
    float vv
) {
    float lo = vv, hi = vv;
    for (int o = 16; o > 0; o >>= 1) {
        lo = fminf(lo, __shfl_xor_sync(0xFFFFFFFFu, lo, o));
        hi = fmaxf(hi, __shfl_xor_sync(0xFFFFFFFFu, hi, o));
    }
    float span = hi - lo;
    float sc = (span > 1e-12f) ? (span * (1.0f / 15.0f)) : 0.0f;
    float inv_sc = (span > 1e-12f) ? (15.0f / span) : 0.0f;
    uint32_t q = static_cast<uint32_t>(fminf(fmaxf(rintf((vv - lo) * inv_sc), 0.0f), 15.0f));
    uint32_t q_hi = __shfl_down_sync(0xFFFFFFFFu, q, 1);
    if ((d & 1u) == 0u) {
        v_cache[si * 64u + (d >> 1)] = static_cast<uint8_t>(q | (q_hi << 4));
    }
    if ((d & 31u) == 0u) {
        KvV4Scale pk;
        pk.lo = __float2half_rn(lo);
        pk.sc = __float2half_rn(sc);
        reinterpret_cast<KvV4Scale*>(v_scales)[si * 4u + (d >> 5)] = pk;
    }
}

__device__ __forceinline__ float4 kv_load_v_q4(
    const uint8_t* __restrict__ v_cache,
    const float* __restrict__ v_scales,
    size_t si,
    uint32_t lane
) {
    uint32_t v2 = reinterpret_cast<const uint16_t*>(v_cache + si * 64u)[lane];
    KvV4Scale pk = reinterpret_cast<const KvV4Scale*>(v_scales)[si * 4u + (lane >> 3)];
    float lo = __half2float(pk.lo);
    float sc = __half2float(pk.sc);
    return make_float4(
        fmaf(static_cast<float>(v2 & 0xFu), sc, lo),
        fmaf(static_cast<float>((v2 >> 4) & 0xFu), sc, lo),
        fmaf(static_cast<float>((v2 >> 8) & 0xFu), sc, lo),
        fmaf(static_cast<float>((v2 >> 12) & 0xFu), sc, lo)
    );
}

#define KV_PAGE_SHIFT 8u
__device__ __forceinline__ uint32_t kv_phys(const uint32_t* __restrict__ page_table, uint32_t slot) {
    return (page_table != nullptr)
        ? ((page_table[slot >> KV_PAGE_SHIFT] << KV_PAGE_SHIFT) | (slot & ((1u << KV_PAGE_SHIFT) - 1u)))
        : slot;
}

// ---------------------------------------------------------------------------
// 5. Tensor Core PTX mma.sync.aligned.m16n8k16 (f16 / bf16 -> f32 accumulate)
//    Two m16n8k16 calls compose one 16x16x16 tile (`c[0..3]` = cols 0..7, `c[4..7]` = cols 8..15).
// ---------------------------------------------------------------------------
struct MmaTile16x16 {
    float v[8]; // [0..3]: n=0..7 (g,2t), (g,2t+1), (g+8,2t), (g+8,2t+1); [4..7]: n=8..15
};

__device__ __forceinline__ MmaTile16x16 mma_zero() {
    MmaTile16x16 r;
    #pragma unroll
    for (int i = 0; i < 8; ++i) r.v[i] = 0.0f;
    return r;
}

__device__ __forceinline__ void st_mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}

__device__ __forceinline__ void st_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}

__device__ __forceinline__ void st_mma_16x16x16_f16(
    MmaTile16x16& c,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0_lo, uint32_t b1_lo,
    uint32_t b0_hi, uint32_t b1_hi
) {
    st_mma_m16n8k16_f16(c.v[0], c.v[1], c.v[2], c.v[3], a0, a1, a2, a3, b0_lo, b1_lo, c.v[0], c.v[1], c.v[2], c.v[3]);
    st_mma_m16n8k16_f16(c.v[4], c.v[5], c.v[6], c.v[7], a0, a1, a2, a3, b0_hi, b1_hi, c.v[4], c.v[5], c.v[6], c.v[7]);
}

__device__ __forceinline__ void st_mma_16x16x16_bf16(
    MmaTile16x16& c,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0_lo, uint32_t b1_lo,
    uint32_t b0_hi, uint32_t b1_hi
) {
    st_mma_m16n8k16_bf16(c.v[0], c.v[1], c.v[2], c.v[3], a0, a1, a2, a3, b0_lo, b1_lo, c.v[0], c.v[1], c.v[2], c.v[3]);
    st_mma_m16n8k16_bf16(c.v[4], c.v[5], c.v[6], c.v[7], a0, a1, a2, a3, b0_hi, b1_hi, c.v[4], c.v[5], c.v[6], c.v[7]);
}

// ---------------------------------------------------------------------------
// 6. Asynchronous global -> shared memory copies (cp.async, sm_80+): a block stages the next
//    tiles of its operands while its warps multiply the current one.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void st_cp_async16(void* smem_dst, const void* src) {
    uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(src) : "memory");
}
__device__ __forceinline__ void st_cp_async16_z(void* smem_dst, const void* src, uint32_t src_bytes) {
    uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(d), "l"(src), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void st_cp_async4(void* smem_dst, const void* src) {
    uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(d), "l"(src) : "memory");
}
__device__ __forceinline__ void st_cp_async8(void* smem_dst, const void* src) {
    uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(d), "l"(src) : "memory");
}
__device__ __forceinline__ void st_cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
// Waits until at most `newer` of this thread's most recent copy groups are still pending.
__device__ __forceinline__ void st_cp_async_wait(uint32_t newer) {
    switch (newer) {
        case 0u: asm volatile("cp.async.wait_group 0;\n" ::: "memory"); break;
        case 1u: asm volatile("cp.async.wait_group 1;\n" ::: "memory"); break;
        case 2u: asm volatile("cp.async.wait_group 2;\n" ::: "memory"); break;
        case 3u: asm volatile("cp.async.wait_group 3;\n" ::: "memory"); break;
        case 4u: asm volatile("cp.async.wait_group 4;\n" ::: "memory"); break;
        case 5u: asm volatile("cp.async.wait_group 5;\n" ::: "memory"); break;
        default: asm volatile("cp.async.wait_group 6;\n" ::: "memory"); break;
    }
}
