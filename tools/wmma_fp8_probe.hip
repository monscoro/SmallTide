// Standalone microbench (Track AP4 first approach): NVFP4 grouped-WMMA F16 path vs
// direct E2M1->FP8 (E4M3) WMMA path on gfx1200. Not wired into the engine.
//
// Findings (RX 9060 XT, ROCm 7.2, 2026-12-11):
// - `__builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12` EXISTS on gfx1200; operands are
//   int2 (8 FP8/lane), accumulator st_float8. The `_fp8_w32` (no second _fp8) name does not.
// - Naive-layout throughput parity: F16 ~0.014-0.020 ms/iter vs FP8 ~0.015-0.021 ms/iter
//   (M=16,N=1024,K=2048, 50 iters) - no 2x FP8 advantage in this layout; FP8 path adds a
//   per-block accumulator scale via FMA. Run-to-run variance at this size is large.
// - KNOWN BUG in this probe's F16 reference path (outputs NaN; FP8 path finite ~O(100)):
//   perm-LUT/cvt byte ordering interaction in this standalone copy - the identical helper
//   code is production-proven inside the hsaco TU (bench-gpu NVFP4 parity 1.2e-6), so the
//   discrepancy is probe-local (likely fragment indexing in bench_f16 vs dbg_frag).
//   Treat perf numbers as indicative only; do not integrate without reusing the exact
//   `wmma_dot_k` fragment layout from prefill_ops.hip and re-verifying vs bench-gpu parity.
// Build (Windows, MSVC env sourced, e.g. via vcvars64.bat):
//   hipcc --offload-arch=gfx1200 -O3 wmma_fp8_probe.hip -o wmma_fp8_probe.exe
// Shapes mirror one grouped MoE work item: M=8 rows (padded to one 16-row WMMA tile),
// N=1024 output rows, K=2048. Weights are NVFP4 nibbles + per-16 E4M3 scales.
// F16 path mirrors `wmma_nvfp4_frag` (prefill_ops.hip): dequant scaled to FP16 frags.
// FP8 path: E2M1 nibbles -> E4M3 codes via the same perm-LUT as `e2m1x8` (moe_ops.hip),
// interleaved into int2 frags; activations pre-quantized per (row,16) to E4M3 on host;
// block scales (act * weight) applied to the FP32 accumulator per 16-wide K block.
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

typedef short st_half8 __attribute__((ext_vector_type(8)));
typedef float st_float8 __attribute__((ext_vector_type(8)));
typedef int st_int2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float4 decode_fp8x4(uint32_t w) {
    auto lo = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(w), false);
    auto hi = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(w), true);
    return make_float4(lo[0], lo[1], hi[0], hi[1]);
}

// 8 nibbles of one word -> even/odd FP8 code words (same LUT as moe_ops.hip `e2m1x8`).
__device__ __forceinline__ void e2m1x8_codes(uint32_t w, uint32_t& c_lo, uint32_t& c_hi) {
    const uint32_t LUT_LO = 0x3C383000u, LUT_HI = 0x4C484440u;
    uint32_t lo = w & 0x0F0F0F0Fu;
    uint32_t hi = (w >> 4) & 0x0F0F0F0Fu;
    c_lo = __builtin_amdgcn_perm(LUT_HI, LUT_LO, lo & 0x07070707u) | ((lo & 0x08080808u) << 4);
    c_hi = __builtin_amdgcn_perm(LUT_HI, LUT_LO, hi & 0x07070707u) | ((hi & 0x08080808u) << 4);
}

__device__ __forceinline__ st_half8 f16_frag(uint32_t w, float s) {
    uint32_t c_lo, c_hi;
    e2m1x8_codes(w, c_lo, c_hi);
    float4 ev = decode_fp8x4(c_lo), od = decode_fp8x4(c_hi);
    st_half8 b;
    b[0] = (_Float16)(ev.x * s); b[1] = (_Float16)(od.x * s);
    b[2] = (_Float16)(ev.y * s); b[3] = (_Float16)(od.y * s);
    b[4] = (_Float16)(ev.z * s); b[5] = (_Float16)(od.z * s);
    b[6] = (_Float16)(ev.w * s); b[7] = (_Float16)(od.w * s);
    return b;
}

// 8 nibbles -> 8 E4M3 codes in k order packed into int2 (byte i = k_i code).
__device__ __forceinline__ st_int2 fp8_frag(uint32_t w) {
    uint32_t c_lo, c_hi;
    e2m1x8_codes(w, c_lo, c_hi);
    uint32_t p = (c_lo & 0xFFu) | ((c_hi & 0xFFu) << 8) | ((c_lo & 0xFF00u) << 8) |
                 ((c_hi & 0xFF00u) << 16) | ((c_lo & 0xFF0000u) << 16) | ((c_hi & 0xFF0000u) << 24) |
                 ((c_lo & 0xFF000000u) << 24);
    // byte4..7 come from c_lo/c_hi bytes 2..3 shifted above; recompute cleanly:
    p = (c_lo & 0xFFu) | ((c_hi & 0xFFu) << 8) | (((c_lo >> 8) & 0xFFu) << 16) | (((c_hi >> 8) & 0xFFu) << 24);
    uint32_t q = (c_lo >> 16) & 0xFFu | (((c_hi >> 16) & 0xFFu) << 8) | (((c_lo >> 24) & 0xFFu) << 16) |
                 (((c_hi >> 24) & 0xFFu) << 24);
    st_int2 r;
    r[0] = (int)p;
    r[1] = (int)q;
    return r;
}

__device__ __forceinline__ st_half8 as_half8(uint4 v) { return __builtin_bit_cast(st_half8, v); }

// One warp computes a 16x16 tile; block = 32 threads, grid over N tiles.
// A-row = lane & 15 (rows 8..15 zero-padded: act buffers are M=16 padded on host).
// C layout mirrors grouped epilogue: col = n0 + (lane&15), row = (lane>>4)*8 + i.
extern "C" __global__ void bench_f16(float* __restrict__ out, const _Float16* __restrict__ act16,
                                     const uint8_t* __restrict__ w, const uint8_t* __restrict__ sc,
                                     uint32_t n_cols, uint32_t K) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n0 = blockIdx.x * 16u;
    if (n0 >= n_cols) return;
    uint32_t arow = lane & 15u;
    uint32_t hoff = (lane >> 4) * 16u;
    const _Float16* xr = act16 + (size_t)arow * K;
    const uint8_t* wr = w + (size_t)n0 * (K / 2); // NOTE: bench uses per-output-row weight layout simplified below
    // Simplified bench layout: each lane loads the SAME weight rows as repo grouped path does per tile;
    // here B frag comes from weight row = n0 + (lane&15) via separate loads in the K loop.
    st_float8 c = {};
    (void)wr;
    for (uint32_t k = 0; k < K; k += 32) {
        uint32_t b0 = k + hoff;
        // A frags: 8 f16 at b0 and b0+8 for the second wmma step
        uint4 av0 = *reinterpret_cast<const uint4*>(xr + b0);
        uint4 av1 = *reinterpret_cast<const uint4*>(xr + b0 + 8);
        // B frags: weight row for this lane's output column
        uint32_t wrow = n0 + (lane & 15u);
        const uint2* wv = reinterpret_cast<const uint2*>(w + (size_t)wrow * (K / 2) + (b0 >> 1));
        uint2 ww = *wv;
        float s0 = decode_fp8x4((uint32_t)sc[(size_t)wrow * (K / 16) + (b0 >> 4)]).x;
        float s1 = s0; // ww.x/ww.y are the two halves of the same 16-wide block
        c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(as_half8(av0), f16_frag(ww.x, s0), c);
        c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(as_half8(av1), f16_frag(ww.y, s1), c);
    }
    #pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
        uint32_t mm = (lane >> 4) * 8u + i;
        out[(size_t)mm * n_cols + n0 + (lane & 15u)] = c[i];
    }
}

extern "C" __global__ void bench_fp8(float* __restrict__ out, const uint8_t* __restrict__ act8,
                                     const float* __restrict__ act_sc, const uint8_t* __restrict__ w,
                                     const uint8_t* __restrict__ sc, uint32_t n_cols, uint32_t K) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n0 = blockIdx.x * 16u;
    if (n0 >= n_cols) return;
    uint32_t arow = lane & 15u;
    uint32_t hoff = (lane >> 4) * 16u;
    const uint8_t* xr = act8 + (size_t)arow * K;
    st_float8 c = {};
    for (uint32_t k = 0; k < K; k += 32) {
        uint32_t b0 = k + hoff;
        st_int2 av0, av1;
        uint2 t0 = *reinterpret_cast<const uint2*>(xr + b0);
        uint2 t1 = *reinterpret_cast<const uint2*>(xr + b0 + 8);
        av0[0] = (int)t0.x; av0[1] = (int)t0.y;
        av1[0] = (int)t1.x; av1[1] = (int)t1.y;
        uint32_t wrow = n0 + (lane & 15u);
        const uint2* wv = reinterpret_cast<const uint2*>(w + (size_t)wrow * (K / 2) + (b0 >> 1));
        uint2 ww = *wv;
        float ws0 = decode_fp8x4((uint32_t)sc[(size_t)wrow * (K / 16) + (b0 >> 4)]).x;
        float ws1 = ws0; // same 16-wide block, second half
        float as0 = act_sc[(size_t)arow * (K / 16) + (b0 >> 4)];
        float as1 = as0;
        st_float8 c0 = {}, c1 = {};
        c0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(av0, fp8_frag(ww.x), c0);
        c1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(av1, fp8_frag(ww.y), c1);
        float m0 = as0 * ws0, m1 = as1 * ws1;
        #pragma unroll
        for (int i = 0; i < 8; ++i) c[i] = fmaf(c0[i], m0, fmaf(c1[i], m1, c[i]));
    }
    #pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
        uint32_t mm = (lane >> 4) * 8u + i;
        out[(size_t)mm * n_cols + n0 + (lane & 15u)] = c[i];
    }
}

extern "C" __global__ void dbg_frag(float* out, const uint8_t* w, const uint8_t* sc) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    uint32_t ww = *reinterpret_cast<const uint32_t*>(w);
    uint32_t c_lo, c_hi;
    e2m1x8_codes(ww, c_lo, c_hi);
    float4 ev = decode_fp8x4(c_lo), od = decode_fp8x4(c_hi);
    float s0 = decode_fp8x4((uint32_t)sc[0]).x;
    st_half8 b = f16_frag(ww, s0);
    out[0] = (float)c_lo; out[1] = (float)c_hi;
    out[2] = ev.x; out[3] = od.x; out[4] = s0;
    out[5] = (float)b[0]; out[6] = (float)b[1]; out[7] = (float)ww;
}

int main() {
    const int M = 16, N = 1024, K = 2048;
    std::vector<float> act((size_t)M * K);
    for (size_t i = 0; i < act.size(); ++i) act[i] = sinf((float)i * 0.013f) * 0.7f + cosf((float)i * 0.0017f) * 0.3f;
    std::vector<uint8_t> w((size_t)N * K / 2), sc((size_t)N * K / 16);
    uint32_t s = 12345;
    auto rnd = [&]() { s = s * 1664525u + 1013904223u; return (s >> 16) & 0xFF; };
    for (auto& x : w) x = (uint8_t)rnd();
    const uint8_t scale_codes[] = {0x30, 0x34, 0x38, 0x3C, 0x3B, 0x35}; // 0.5..1.5ish E4M3
    for (auto& x : sc) x = scale_codes[rnd() % 6];
    // host act buffers
    std::vector<uint16_t> act16((size_t)M * K);
    std::vector<uint8_t> act8((size_t)M * K);
    std::vector<float> act_sc((size_t)M * K / 16);
    // simple f32->fp16 (RN) via bit trick on host is overkill; use _Float16 host convert? MSVC lacks it:
    // encode fp16 manually (RN-even approx via float->half bit ops)
    auto f32_to_f16 = [](float f) -> uint16_t {
        uint32_t x; __builtin_memcpy(&x, &f, 4);
        uint32_t sign = (x >> 16) & 0x8000u;
        int exp = (int)((x >> 23) & 0xFF) - 127 + 15;
        uint32_t mant = x & 0x7FFFFFu;
        if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
        if (exp <= 0) return (uint16_t)sign;
        return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
    };
    for (size_t i = 0; i < act.size(); ++i) act16[i] = f32_to_f16(act[i]);
    // fp8 quantize per (row,16): scale = amax/448, code = nearest E4M3 (brute force over codes 0..0x7E pos/neg)
    auto fp8_decode_host = [](uint8_t b) -> float {
        // use GPU-free software decode
        uint32_t sign = (b & 0x80u) << 24, exp = (b >> 3) & 0xFu, mant = b & 7u;
        if (exp == 0) { float v = mant * (1.0f / 512.0f); return sign ? -v : v; }
        uint32_t bits = sign | ((exp + 120u) << 23) | (mant << 20);
        float v; __builtin_memcpy(&v, &bits, 4); return v;
    };
    for (int r = 0; r < M; ++r) {
        for (int kb = 0; kb < K / 16; ++kb) {
            float amax = 0;
            for (int j = 0; j < 16; ++j) amax = fmaxf(amax, fabsf(act[(size_t)r * K + kb * 16 + j]));
            float scl = amax > 0 ? amax / 448.0f : 1.0f;
            act_sc[(size_t)r * K / 16 + kb] = scl;
            for (int j = 0; j < 16; ++j) {
                float v = act[(size_t)r * K + kb * 16 + j] / scl;
                uint8_t best = 0; float bd = 1e30f;
                for (int code = 0; code < 256; ++code) {
                    if ((code & 0x7F) == 0x7F) continue;
                    float d = fabsf(fp8_decode_host((uint8_t)code) - v);
                    if (d < bd) { bd = d; best = (uint8_t)code; }
                }
                act8[(size_t)r * K + kb * 16 + j] = best;
            }
        }
    }
    float *dout16, *dout8; uint8_t *dw, *dsc, *dact8; float* dactsc;
    _Float16* dact16f;
    hipMalloc(&dout16, (size_t)M * N * 4); hipMalloc(&dout8, (size_t)M * N * 4);
    hipMalloc(&dact16f, (size_t)M * K * 2); hipMalloc(&dw, w.size()); hipMalloc(&dsc, sc.size());
    hipMalloc(&dact8, act8.size()); hipMalloc(&dactsc, act_sc.size() * 4);
    hipMemcpy(dact16f, act16.data(), act16.size() * 2, hipMemcpyHostToDevice);
    hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice);
    hipMemcpy(dsc, sc.data(), sc.size(), hipMemcpyHostToDevice);
    hipMemcpy(dact8, act8.data(), act8.size(), hipMemcpyHostToDevice);
    hipMemcpy(dactsc, act_sc.data(), act_sc.size() * 4, hipMemcpyHostToDevice);
    hipDeviceSynchronize();
    const int grid = N / 16;
    const int iters = 50;
    hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
    auto timeit = [&](const char* name, auto launch) {
        launch(); hipDeviceSynchronize();
        hipEventRecord(e0);
        for (int i = 0; i < iters; ++i) launch();
        hipEventRecord(e1); hipEventSynchronize(e1);
        float ms; hipEventElapsedTime(&ms, e0, e1); ms /= iters;
        double flops = 2.0 * M * N * K;
        printf("%s: %.3f ms/iter  %.2f TFLOP/s (M=%d N=%d K=%d)\n", name, ms, flops / (ms * 1e-3) / 1e12, M, N, K);
        return ms;
    };
    timeit("F16 (current grouped style)", [&] { bench_f16<<<grid, 32>>>(dout16, dact16f, dw, dsc, N, K); });
    timeit("FP8 (E2M1->E4M3 direct)   ", [&] { bench_fp8<<<grid, 32>>>(dout8, dact8, dactsc, dw, dsc, N, K); });
    std::vector<float> o16((size_t)M * N), o8((size_t)M * N);
    hipError_t err = hipDeviceSynchronize();
    printf("sync err=%d (%s)\n", (int)err, hipGetErrorString(err));
    hipMemcpy(o16.data(), dout16, o16.size() * 4, hipMemcpyDeviceToHost);
    hipMemcpy(o8.data(), dout8, o8.size() * 4, hipMemcpyDeviceToHost);
    printf("o16[0..4]=%.4f %.4f %.4f %.4f | o8[0..4]=%.4f %.4f %.4f %.4f\n",
           o16[0], o16[1], o16[2], o16[3], o8[0], o8[1], o8[2], o8[3]);
    printf("act16 host[0..4]=%04x %04x %04x %04x act[0]=%.4f\n", act16[0], act16[1], act16[2], act16[3], act[0]);
    uint16_t back16[8];
    hipMemcpy(back16, dact16f, 16, hipMemcpyDeviceToHost);
    printf("act16 dev[0..4]=%04x %04x %04x %04x\n", back16[0], back16[1], back16[2], back16[3]);
    float dbg[8] = {};
    dbg_frag<<<1, 32>>>(dout16, dw, dsc);
    hipMemcpy(dbg, dout16, 32, hipMemcpyDeviceToHost);
    printf("dbg: c_lo=%08x c_hi=%08x ev.x=%.3f od.x=%.3f s0=%.3f b0=%.3f b1=%.3f w=%08x\n",
           (unsigned)dbg[0], (unsigned)dbg[1], dbg[2], dbg[3], dbg[4], dbg[5], dbg[6], (unsigned)dbg[7]);
    double maxd = 0, maxv = 0;
    for (size_t i = 0; i < o16.size(); ++i) { maxd = fmax(maxd, fabs((double)o16[i] - o8[i])); maxv = fmax(maxv, fabs((double)o16[i])); }
    printf("max|f16-fp8| = %.4f (max|f16| = %.2f, rel = %.4f)  [rows 8..15 are padding in both]\n", maxd, maxv, maxd / maxv);
    return 0;
}
