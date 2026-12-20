import pathlib

src = pathlib.Path("crates/smalltide-backend-hip/kernels/qwen4_ops.hip").read_text()
start = src.index('extern "C" __global__ void smalltide_qwen4_doorbell_publish_f32(')
end = src.index('// Grid: (1, 1, 1), Block: 256.\n// Fuses 256-expert')
kernel = src[start:end]

def variant(name, transform):
    k = kernel.replace("smalltide_qwen4_doorbell_publish_f32", name)
    return transform(k)

relaxed = variant("pub_relaxed", lambda k: k.replace(
    "__hip_atomic_store(reinterpret_cast<uint64_t*>(slot + 0u), s_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);",
    "__hip_atomic_store(reinterpret_cast<uint64_t*>(slot + 0u), s_seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);"))

plain = variant("pub_plain", lambda k: k.replace(
    "__hip_atomic_store(reinterpret_cast<uint64_t*>(slot + 0u), s_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);",
    "*reinterpret_cast<uint64_t*>(slot + 0u) = s_seq;"))

noquant = variant("pub_noquant", lambda k: k.replace(
    "    uint32_t mc = s_miss_cnt;\n    if (mc > 0u) {",
    "    uint32_t mc = s_miss_cnt;\n    if (mc > 0u && false) {"))

header = r'''// Microbenchmark for smalltide_qwen4_doorbell_publish_f32 (HIP, gfx1200).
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

'''

main = r'''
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
'''

out = header + relaxed + "\n" + plain + "\n" + noquant + main
pathlib.Path("bench/rdna4/publish_bench.hip").write_text(out)
print("written", len(out))
