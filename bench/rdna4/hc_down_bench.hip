// Microbenchmark + correctness for smalltide_qwen4_hc_down_inj_fp8_f32 (HIP, gfx1200).
// Shapes mirror Qwen4-35B-A3B: hidden=2048, hc_count=4, hc_lowrank=256,
// hc.down [256 x 8192] FP8, hc.inject [16 x 8192] FP8 -> 272 blocks @ 256 threads.
// Build (from repo root, MSVC env loaded):
//   hipcc --offload-arch=gfx1200 -O3 -ffast-math bench/rdna4/hc_down_bench.hip -o hc_down_bench.exe
// Run: ./hc_down_bench.exe [iters]
#include "../../crates/smalltide-backend-hip/kernels/core_ops.hip"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>

static float sw_decode_fp8(uint8_t b) {
    uint32_t sign = (b & 0x80u) << 24;
    uint32_t exp  = (b >> 3) & 0x0Fu;
    uint32_t mant = b & 0x07u;
    float v;
    if (exp == 0u) v = ldexpf((float)mant, -9);              // subnormal: mant/8 * 2^-6
    else if (exp == 15u && mant == 7u) v = 0.0f;             // NaN code (never produced)
    else v = ldexpf(1.0f + (float)mant / 8.0f, (int)exp - 7);
    uint32_t bits = sign | ((exp == 0u ? 0u : (exp + 112u) << 23)) | (mant << 20);
    // simpler: recompute via value semantics for normal/subnormal
    (void)bits;
    return sign ? -v : v;
}

int main(int argc, char** argv) {
    int iters = (argc > 1) ? atoi(argv[1]) : 200;
    const uint32_t ND = 256, NI = 16, K = 8192;
    hipSetDevice(0);
    std::vector<uint8_t> wd((size_t)ND * K), wi((size_t)NI * K);
    std::vector<float> sd(ND), si(NI), xh((size_t)8 * K);
    srand(1234);
    for (auto& v : wd) v = (uint8_t)(rand() & 0x7E);          // never NaN/Inf codes
    for (auto& v : wi) v = (uint8_t)(rand() & 0x7E);
    for (auto& v : sd) v = 0.001f * (float)(rand() % 1000) / 1000.0f;
    for (auto& v : si) v = 0.001f * (float)(rand() % 1000) / 1000.0f;
    for (auto& v : xh) v = ((float)rand() / RAND_MAX - 0.5f) * 0.02f;

    uint8_t *dwd, *dwi; float *dsd, *dsi, *dx, *dyd, *dyi;
    hipMalloc(&dwd, wd.size()); hipMalloc(&dwi, wi.size());
    hipMalloc(&dsd, sd.size()*4); hipMalloc(&dsi, si.size()*4);
    hipMalloc(&dx, xh.size()*4); hipMalloc(&dyd, (size_t)8*ND*4); hipMalloc(&dyi, (size_t)8*NI*4);
    hipMemcpy(dwd, wd.data(), wd.size(), hipMemcpyHostToDevice);
    hipMemcpy(dwi, wi.data(), wi.size(), hipMemcpyHostToDevice);
    hipMemcpy(dsd, sd.data(), sd.size()*4, hipMemcpyHostToDevice);
    hipMemcpy(dsi, si.data(), si.size()*4, hipMemcpyHostToDevice);
    hipMemcpy(dx, xh.data(), xh.size()*4, hipMemcpyHostToDevice);

    printf("rows,median_us,iters,check\n");
    for (uint32_t rows = 1; rows <= 8; ++rows) {
        auto launch = [&]() {
            smalltide_qwen4_hc_down_inj_fp8_f32<<<ND + NI, 256, 0, 0>>>(
                dyd, dyi, dx, dwd, dsd, dwi, dsi, rows, ND, NI, K);
        };
        launch(); hipDeviceSynchronize();
        auto err = hipGetLastError();
        if (err != hipSuccess) { printf("%u,LAUNCH_FAIL,%s\n", rows, hipGetErrorString(err)); return 1; }
        // CPU reference
        std::vector<float> rd((size_t)rows * ND), ri((size_t)rows * NI);
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t n = 0; n < ND; ++n) {
                double acc = 0;
                for (uint32_t k = 0; k < K; ++k) acc += (double)sw_decode_fp8(wd[(size_t)n*K+k]) * xh[(size_t)r*K+k];
                rd[(size_t)r*ND+n] = (float)(acc * sd[n]);
            }
            for (uint32_t n = 0; n < NI; ++n) {
                double acc = 0;
                for (uint32_t k = 0; k < K; ++k) acc += (double)sw_decode_fp8(wi[(size_t)n*K+k]) * xh[(size_t)r*K+k];
                ri[(size_t)r*NI+n] = (float)(acc * si[n]);
            }
        }
        std::vector<float> od((size_t)rows*ND), oi((size_t)rows*NI);
        hipMemcpy(od.data(), dyd, od.size()*4, hipMemcpyDeviceToHost);
        hipMemcpy(oi.data(), dyi, oi.size()*4, hipMemcpyDeviceToHost);
        double maxdiff = 0;
        for (size_t i = 0; i < od.size(); ++i) maxdiff = std::max(maxdiff, (double)fabsf(od[i]-rd[i]));
        for (size_t i = 0; i < oi.size(); ++i) maxdiff = std::max(maxdiff, (double)fabsf(oi[i]-ri[i]));

        // Time a burst of back-to-back launches between two events (per-launch
        // event timing would include host launch latency while the stream is idle).
        std::vector<float> times;
        hipEvent_t a, b; hipEventCreate(&a); hipEventCreate(&b);
        for (int rep = 0; rep < 7; ++rep) {
            hipEventRecord(a, 0);
            for (int it = 0; it < iters; ++it) launch();
            hipEventRecord(b, 0);
            hipEventSynchronize(b);
            float ms; hipEventElapsedTime(&ms, a, b); times.push_back(ms * 1000.0f / (float)iters);
        }
        std::sort(times.begin(), times.end());
        printf("%u,%.2f,%d,maxdiff=%.6g\n", rows, times[times.size()/2], iters, maxdiff);
        fflush(stdout);
    }
    return 0;
}
