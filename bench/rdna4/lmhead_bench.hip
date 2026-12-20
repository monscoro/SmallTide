// Microbenchmark + correctness for the fused FP8 LM-head argmax (HIP, gfx1200).
// Shapes mirror Qwen4 decode: vocab=151936, k_cols=2048, chunk_cols=128,
// grid=(vocab/128,1,1) x 128 threads (engine/backend launch configuration).
// Build (repo root, MSVC env loaded):
//   hipcc --offload-arch=gfx1200 -O3 -ffast-math bench/rdna4/lmhead_bench.hip -o lmhead_bench.exe
// Run: lmhead_bench.exe [rows]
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
    if (exp == 0u) v = ldexpf((float)mant, -9);
    else if (exp == 15u && mant == 7u) v = 0.0f;
    else v = ldexpf(1.0f + (float)mant / 8.0f, (int)exp - 7);
    return sign ? -v : v;
}

int main(int argc, char** argv) {
    uint32_t rows = (argc > 1) ? (uint32_t)atoi(argv[1]) : 1u;
    const uint32_t VOCAB = 151936;
    // k_cols: 2048 = Qwen4 decode shape, 4096 = upper bound of the kernel contract.
    const uint32_t K = (argc > 3) ? (uint32_t)atoi(argv[3]) : 2048u;
    const uint32_t CHUNK = (argc > 2) ? (uint32_t)atoi(argv[2]) : 128u;
    const uint32_t NC = (VOCAB + CHUNK - 1) / CHUNK;
    hipSetDevice(0);
    std::vector<uint8_t> w((size_t)VOCAB * K);
    std::vector<float> sc(VOCAB), x((size_t)rows * K);
    srand(4242);
    for (auto& v : w) v = (uint8_t)(rand() & 0x7E);
    for (auto& v : sc) v = 0.001f * (float)(rand() % 1000) / 1000.0f;
    for (auto& v : x) v = ((float)rand() / RAND_MAX - 0.5f) * 0.02f;

    uint8_t* dw; float *dsc, *dx, *dpv, *dov; uint32_t *dpi, *dot;
    hipMalloc(&dw, w.size()); hipMalloc(&dsc, sc.size()*4); hipMalloc(&dx, x.size()*4);
    hipMalloc(&dpv, (size_t)rows*NC*4); hipMalloc(&dpi, (size_t)rows*NC*4);
    hipMalloc(&dot, rows*4); hipMalloc(&dov, rows*4);
    hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice);
    hipMemcpy(dsc, sc.data(), sc.size()*4, hipMemcpyHostToDevice);
    hipMemcpy(dx, x.data(), x.size()*4, hipMemcpyHostToDevice);

    auto launch = [&]() {
        smalltide_qwen4_lmhead_argmax_f32<<<NC, 128, 0, 0>>>(dpv, dpi, dx, dw, dsc, rows, VOCAB, K, CHUNK);
        smalltide_qwen4_argmax_reduce_f32<<<rows, 32, 0, 0>>>(dot, dov, dpv, dpi, rows, NC);
    };
    launch(); hipDeviceSynchronize();
    auto err = hipGetLastError();
    if (err != hipSuccess) { printf("LAUNCH_FAIL %s\n", hipGetErrorString(err)); return 1; }

    // CPU reference argmax per row (first max wins, matching kernel > semantics:
    // warps scan ascending v, chunks ascending; ties keep the lower index
    // within a warp/chunk but cross-chunk ties are index-ordered by scan too).
    std::vector<uint32_t> tok(rows); std::vector<float> val(rows);
    for (uint32_t r = 0; r < rows; ++r) {
        float bv = -3.4028235e38f; uint32_t bi = 0;
        for (uint32_t v = 0; v < VOCAB; ++v) {
            double acc = 0;
            const uint8_t* wr = &w[(size_t)v * K];
            const float* xr = &x[(size_t)r * K];
            for (uint32_t k = 0; k < K; ++k) acc += (double)sw_decode_fp8(wr[k]) * xr[k];
            float logit = (float)(acc * sc[v]);
            if (logit > bv) { bv = logit; bi = v; }
        }
        tok[r] = bi; val[r] = bv;
    }
    std::vector<uint32_t> otok(rows); std::vector<float> oval(rows);
    hipMemcpy(otok.data(), dot, rows*4, hipMemcpyDeviceToHost);
    hipMemcpy(oval.data(), dov, rows*4, hipMemcpyDeviceToHost);
    bool ok = true;
    for (uint32_t r = 0; r < rows; ++r) {
        printf("row%u gpu_tok=%u cpu_tok=%u gpu_val=%.6g cpu_val=%.6g\n", r, otok[r], tok[r], oval[r], val[r]);
        if (otok[r] != tok[r]) ok = false;
    }

    std::vector<float> times;
    hipEvent_t a, b; hipEventCreate(&a); hipEventCreate(&b);
    const int ITERS = 200;
    for (int rep = 0; rep < 7; ++rep) {
        hipEventRecord(a, 0);
        for (int it = 0; it < ITERS; ++it) launch();
        hipEventRecord(b, 0); hipEventSynchronize(b);
        float ms; hipEventElapsedTime(&ms, a, b); times.push_back(ms * 1000.0f / ITERS);
    }
    std::sort(times.begin(), times.end());
    double gb = (double)VOCAB * K / 1e9;
    printf("rows=%u chunk=%u k_cols=%u median_us=%.1f weight_GB=%.3f eff_GBps=%.1f check=%s\n",
           rows, CHUNK, K, times[times.size()/2], gb, gb / (times[times.size()/2] * 1e-6), ok ? "OK" : "MISMATCH");
    return ok ? 0 : 2;
}
