// Microbenchmark for smalltide_qwen4_hc_inject_f32 (HIP, gfx1200).
// Launch config mirrors the backend: grid=(hc_count, rows), block=256.
// Build: hipcc --offload-arch=gfx1200 -O3 -ffast-math bench/rdna4/hc_inject_bench.hip -o hc_inject_bench.exe
#include "../../crates/smalltide-backend-hip/kernels/core_ops.hip"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>

int main(int argc, char** argv) {
    uint32_t rows = (argc > 1) ? (uint32_t)atoi(argv[1]) : 1u;
    const uint32_t C = 4, H = 2048;
    hipSetDevice(0);
    std::vector<float> hyper((size_t)rows * C * H), y((size_t)rows * H), inj((size_t)rows * 16),
        hn((size_t)rows * C * H), nw((size_t)C * H), sho((size_t)rows * H), shg((size_t)rows * 16);
    srand(99);
    auto fill = [](std::vector<float>& v) { for (auto& x : v) x = ((float)rand() / RAND_MAX - 0.5f); };
    fill(hyper); fill(y); fill(inj); fill(nw); fill(sho); fill(shg);

    float *dh, *dy, *di, *dhn, *dnw, *dsho, *dshg;
    auto alloc = [&](float** p, const std::vector<float>& v) { hipMalloc(p, v.size()*4); hipMemcpy(*p, v.data(), v.size()*4, hipMemcpyHostToDevice); };
    alloc(&dh, hyper); alloc(&dy, y); alloc(&di, inj); alloc(&dhn, hn); alloc(&dnw, nw); alloc(&dsho, sho); alloc(&dshg, shg);

    auto launch = [&](bool with_norm, bool with_shared) {
        smalltide_qwen4_hc_inject_f32<<<dim3(C, rows), 256, 0, 0>>>(
            dh, dy, di,
            with_norm ? dhn : nullptr, with_norm ? dnw : nullptr,
            with_shared ? dsho : nullptr, with_shared ? dshg : nullptr,
            rows, C, H, 1e-6f);
    };
    struct Cfg { const char* name; bool norm; bool shared; };
    for (auto cfg : {Cfg{"norm-only", true, false}, Cfg{"norm+shared", true, true}, Cfg{"plain", false, false}}) {
        launch(cfg.norm, cfg.shared); hipDeviceSynchronize();
        auto err = hipGetLastError();
        if (err != hipSuccess) { printf("%s LAUNCH_FAIL %s\n", cfg.name, hipGetErrorString(err)); return 1; }
        std::vector<float> times;
        hipEvent_t a,b; hipEventCreate(&a); hipEventCreate(&b);
        const int ITERS = 1000;
        for (int rep = 0; rep < 7; ++rep) {
            hipEventRecord(a,0);
            for (int i=0;i<ITERS;++i) launch(cfg.norm, cfg.shared);
            hipEventRecord(b,0); hipEventSynchronize(b);
            float ms; hipEventElapsedTime(&ms,a,b); times.push_back(ms*1000.0f/ITERS);
        }
        std::sort(times.begin(), times.end());
        printf("rows=%u %s median_us=%.2f\n", rows, cfg.name, times[times.size()/2]);
        fflush(stdout);
    }
    return 0;
}
