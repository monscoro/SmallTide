// Variant A/B for the FP8 GEMV path (rows=1 dense projections), gfx1200.
// Shapes: single segment [ROWS x 2048] FP8 (GDN in_proj magnitude ~10288 rows).
// Variants: baseline warp-per-row (production gemv_multi FP8 path),
// u4 (4 k-chunks loaded upfront), ilv2 (warp computes 2 rows, x reused).
// Build: hipcc --offload-arch=gfx1200 -O3 -ffast-math bench/rdna4/gemv_variants.hip -o gemv_variants.exe
#include "../../crates/smalltide-backend-hip/kernels/core_ops.hip"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <string>

__global__ void gemv_u4(const uint8_t* __restrict__ w, const float* __restrict__ scale,
                        const float* __restrict__ x, float* __restrict__ y,
                        uint32_t n_rows, uint32_t k_cols) {
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp;
    if (row >= n_rows) return;
    const float4* xv = reinterpret_cast<const float4*>(x);
    const uint4* w_vec = reinterpret_cast<const uint4*>(w + static_cast<size_t>(row) * k_cols);
    uint32_t k16 = k_cols >> 4;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    auto dot16 = [&](uint4 w16, uint32_t c) {
        uint32_t b4 = c << 2;
        float4 x0 = xv[b4 + 0], x1 = xv[b4 + 1], x2 = xv[b4 + 2], x3 = xv[b4 + 3];
        float4 d0 = decode_fp8x4(w16.x), d1 = decode_fp8x4(w16.y), d2 = decode_fp8x4(w16.z), d3 = decode_fp8x4(w16.w);
        a0 = fmaf(d0.x, x0.x, a0); a0 = fmaf(d0.y, x0.y, a0); a0 = fmaf(d0.z, x0.z, a0); a0 = fmaf(d0.w, x0.w, a0);
        a1 = fmaf(d1.x, x1.x, a1); a1 = fmaf(d1.y, x1.y, a1); a1 = fmaf(d1.z, x1.z, a1); a1 = fmaf(d1.w, x1.w, a1);
        a2 = fmaf(d2.x, x2.x, a2); a2 = fmaf(d2.y, x2.y, a2); a2 = fmaf(d2.z, x2.z, a2); a2 = fmaf(d2.w, x2.w, a2);
        a3 = fmaf(d3.x, x3.x, a3); a3 = fmaf(d3.y, x3.y, a3); a3 = fmaf(d3.z, x3.z, a3); a3 = fmaf(d3.w, x3.w, a3);
    };
    uint32_t c = lane;
    for (; c + 96u < k16; c += 128u) {
        uint4 wa = w_vec[c], wb = w_vec[c + 32u], wc = w_vec[c + 64u], wd = w_vec[c + 96u];
        dot16(wa, c); dot16(wb, c + 32u); dot16(wc, c + 64u); dot16(wd, c + 96u);
    }
    for (; c < k16; c += 32u) dot16(w_vec[c], c);
    float s = wave32_sum((a0 + a1) + (a2 + a3));
    if (lane == 0u) y[row] = s * scale[row];
}

template <int RPB>
__global__ void gemv_ilv(const uint8_t* __restrict__ w, const float* __restrict__ scale,
                         const float* __restrict__ x, float* __restrict__ y,
                         uint32_t n_rows, uint32_t k_cols) {
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    uint32_t warps_total = gridDim.x * 4u;
    uint32_t row0 = blockIdx.x * 4u + warp;
    const float4* xv = reinterpret_cast<const float4*>(x);
    uint32_t k16 = k_cols >> 4;
    float acc[RPB][4];
    #pragma unroll
    for (int j = 0; j < RPB; ++j)
        #pragma unroll
        for (int q = 0; q < 4; ++q) acc[j][q] = 0.0f;
    uint32_t rows_here[RPB];
    const uint4* wv_ptr[RPB];
    #pragma unroll
    for (int j = 0; j < RPB; ++j) {
        rows_here[j] = row0 + j * warps_total;
        wv_ptr[j] = reinterpret_cast<const uint4*>(w + static_cast<size_t>(rows_here[j]) * k_cols);
    }
    // Loop over k-chunks; load x once per chunk, reuse for all RPB rows.
    for (uint32_t c0 = lane; c0 < k16; c0 += 32u) {
        uint32_t base4 = c0 << 2;
        float4 x0 = xv[base4 + 0], x1 = xv[base4 + 1], x2 = xv[base4 + 2], x3 = xv[base4 + 3];
        #pragma unroll
        for (int j = 0; j < RPB; ++j) {
            if (rows_here[j] >= n_rows) continue;
            uint4 w16 = wv_ptr[j][c0];
            float4 d0 = decode_fp8x4(w16.x), d1 = decode_fp8x4(w16.y), d2 = decode_fp8x4(w16.z), d3 = decode_fp8x4(w16.w);
            acc[j][0] = fmaf(d0.x, x0.x, acc[j][0]); acc[j][0] = fmaf(d0.y, x0.y, acc[j][0]); acc[j][0] = fmaf(d0.z, x0.z, acc[j][0]); acc[j][0] = fmaf(d0.w, x0.w, acc[j][0]);
            acc[j][1] = fmaf(d1.x, x1.x, acc[j][1]); acc[j][1] = fmaf(d1.y, x1.y, acc[j][1]); acc[j][1] = fmaf(d1.z, x1.z, acc[j][1]); acc[j][1] = fmaf(d1.w, x1.w, acc[j][1]);
            acc[j][2] = fmaf(d2.x, x2.x, acc[j][2]); acc[j][2] = fmaf(d2.y, x2.y, acc[j][2]); acc[j][2] = fmaf(d2.z, x2.z, acc[j][2]); acc[j][2] = fmaf(d2.w, x2.w, acc[j][2]);
            acc[j][3] = fmaf(d3.x, x3.x, acc[j][3]); acc[j][3] = fmaf(d3.y, x3.y, acc[j][3]); acc[j][3] = fmaf(d3.z, x3.z, acc[j][3]); acc[j][3] = fmaf(d3.w, x3.w, acc[j][3]);
        }
    }
    #pragma unroll
    for (int j = 0; j < RPB; ++j) {
        if (rows_here[j] >= n_rows) continue;
        float s = wave32_sum((acc[j][0] + acc[j][1]) + (acc[j][2] + acc[j][3]));
        if (lane == 0u) y[rows_here[j]] = s * scale[rows_here[j]];
    }
}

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
    uint32_t ROWS = (argc > 1) ? (uint32_t)atoi(argv[1]) : 10288u;
    const uint32_t K = 2048;
    hipSetDevice(0);
    std::vector<uint8_t> w((size_t)ROWS * K);
    std::vector<float> sc(ROWS), x(K), y(ROWS);
    srand(777);
    for (auto& v : w) v = (uint8_t)(rand() & 0x7E);
    for (auto& v : sc) v = 0.001f * (float)(rand() % 1000) / 1000.0f;
    for (auto& v : x) v = ((float)rand() / RAND_MAX - 0.5f) * 0.02f;

    uint8_t* dw; float *dsc, *dx, *dy;
    hipMalloc(&dw, w.size()); hipMalloc(&dsc, sc.size()*4); hipMalloc(&dx, x.size()*4); hipMalloc(&dy, y.size()*4);
    hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice);
    hipMemcpy(dsc, sc.data(), sc.size()*4, hipMemcpyHostToDevice);
    hipMemcpy(dx, x.data(), x.size()*4, hipMemcpyHostToDevice);

    GemvMultiArgs args{};
    args.seg[0] = GemvSeg{dw, dsc, dx, dy, ROWS, K, 0u, 0u};
    args.n_seg = 1; args.total_rows = ROWS;
    uint32_t grid_base = (ROWS + 3) / 4;

    struct Var { std::string name; int kind; uint32_t grid; };
    std::vector<Var> vars = {
        {"baseline", 0, grid_base},
        {"u4", 1, grid_base},
        {"ilv2", 2, (grid_base + 1) / 2},
        {"ilv4", 3, (grid_base + 3) / 4},
    };
    auto launch_var = [&](const Var& var) {
        switch (var.kind) {
            case 0: smalltide_gemv_multi<<<var.grid, 128, 0, 0>>>(args); break;
            case 1: gemv_u4<<<var.grid, 128, 0, 0>>>(dw, dsc, dx, dy, ROWS, K); break;
            case 2: gemv_ilv<2><<<var.grid, 128, 0, 0>>>(dw, dsc, dx, dy, ROWS, K); break;
            case 3: gemv_ilv<4><<<var.grid, 128, 0, 0>>>(dw, dsc, dx, dy, ROWS, K); break;
        }
    };

    // CPU reference (full).
    std::vector<float> ref(ROWS);
    for (uint32_t r = 0; r < ROWS; ++r) {
        double acc = 0;
        const uint8_t* wr = &w[(size_t)r * K];
        for (uint32_t k = 0; k < K; ++k) acc += (double)sw_decode_fp8(wr[k]) * x[k];
        ref[r] = (float)(acc * sc[r]);
    }

    printf("variant,rows,median_us,eff_GBps,maxdiff_vs_cpu\n");
    for (auto& var : vars) {
        hipMemset(dy, 0, y.size()*4);
        launch_var(var); hipDeviceSynchronize();
        auto err = hipGetLastError();
        if (err != hipSuccess) { printf("%s LAUNCH_FAIL %s\n", var.name.c_str(), hipGetErrorString(err)); return 1; }
        hipMemcpy(y.data(), dy, y.size()*4, hipMemcpyDeviceToHost);
        double md = 0; for (uint32_t r = 0; r < ROWS; ++r) md = std::max(md, (double)fabsf(y[r] - ref[r]));

        std::vector<float> times;
        hipEvent_t a,b; hipEventCreate(&a); hipEventCreate(&b);
        const int ITERS = 200;
        for (int rep = 0; rep < 7; ++rep) {
            hipEventRecord(a,0);
            for (int i=0;i<ITERS;++i) launch_var(var);
            hipEventRecord(b,0); hipEventSynchronize(b);
            float ms; hipEventElapsedTime(&ms,a,b); times.push_back(ms*1000.0f/ITERS);
        }
        std::sort(times.begin(), times.end());
        double med = times[times.size()/2];
        double gb = (double)ROWS * K / 1e9;
        printf("%s,%u,%.1f,%.1f,%.3g\n", var.name.c_str(), ROWS, med, gb/(med*1e-6), md);
        fflush(stdout);
    }
    return 0;
}
