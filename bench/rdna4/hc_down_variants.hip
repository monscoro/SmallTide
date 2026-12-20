// Variant A/B for smalltide_qwen4_hc_down_inj_fp8_f32 (HIP, gfx1200):
// NOTE (2026-12-20): production now contains interleave-2 for rows>=2 (even
// shapes), so re-running compares the variant against itself there. The
// recorded A/B numbers live in docs/rdna4/benchmark-results.md.
// production generic path vs interleave-2 (one block computes 2 output rows,
// x loaded once per k-chunk and reused for both rows).
// Build: hipcc --offload-arch=gfx1200 -O3 -ffast-math bench/rdna4/hc_down_variants.hip -o hc_down_variants.exe
#include "../../crates/smalltide-backend-hip/kernels/core_ops.hip"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <string>

// Generic-path replica with ROWS_OUT output rows per block (contiguous rows).
template <int ROWS_OUT>
__global__ void hc_down_inj_ilv(
    float* __restrict__ y_down, float* __restrict__ y_inj,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_down, const float* __restrict__ sc_down,
    const uint8_t* __restrict__ w_inj, const float* __restrict__ sc_inj,
    uint32_t rows, uint32_t n_down, uint32_t n_inj, uint32_t k_cols
) {
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t row_base = blockIdx.x * ROWS_OUT;
    // All ROWS_OUT rows must be on the same side (down/inj) - guaranteed by the
    // bench shapes (n_down even, ROWS_OUT divides it) and checked by caller grid.
    bool is_inj = (row_base >= n_down);
    uint32_t n_lim = is_inj ? n_inj : n_down;
    uint32_t row_loc = is_inj ? (row_base - n_down) : row_base;
    const uint8_t* wmat = is_inj ? w_inj : w_down;
    const float* scv = is_inj ? sc_inj : sc_down;
    float* yout = is_inj ? y_inj : y_down;

    float acc[ROWS_OUT][8];
    #pragma unroll
    for (int j = 0; j < ROWS_OUT; ++j)
        #pragma unroll
        for (int r = 0; r < 8; ++r) acc[j][r] = 0.0f;

    uint32_t k16 = k_cols >> 4;
    for (uint32_t i = tid; i < k16; i += 256u) {
        uint4 wv[ROWS_OUT];
        #pragma unroll
        for (int j = 0; j < ROWS_OUT; ++j)
            wv[j] = reinterpret_cast<const uint4*>(wmat + static_cast<size_t>(row_loc + j) * k_cols)[i];
        uint32_t x4_off = i << 2;
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            if (r < rows) {
                const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * k_cols) + x4_off;
                float4 x0 = xp[0u], x1 = xp[1u], x2 = xp[2u], x3 = xp[3u];
                #pragma unroll
                for (int j = 0; j < ROWS_OUT; ++j) {
                    float4 f0 = decode_fp8x4(wv[j].x);
                    float4 f1 = decode_fp8x4(wv[j].y);
                    float4 f2 = decode_fp8x4(wv[j].z);
                    float4 f3 = decode_fp8x4(wv[j].w);
                    float s = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, fmaf(f0.z, x0.z, f0.w * x0.w)));
                    s = fmaf(f1.x, x1.x, fmaf(f1.y, x1.y, fmaf(f1.z, x1.z, fmaf(f1.w, x1.w, s))));
                    s = fmaf(f2.x, x2.x, fmaf(f2.y, x2.y, fmaf(f2.z, x2.z, fmaf(f2.w, x2.w, s))));
                    s = fmaf(f3.x, x3.x, fmaf(f3.y, x3.y, fmaf(f3.z, x3.z, f3.w * x3.w + s)));
                    acc[j][r] += s;
                }
            }
        }
    }

    __shared__ float s_red[ROWS_OUT][8][8];
    #pragma unroll
    for (int j = 0; j < ROWS_OUT; ++j) {
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            if (r < rows) {
                float ws = wave32_sum(acc[j][r]);
                if (lane == 0u) s_red[j][r][wid] = ws;
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < ROWS_OUT; ++j) {
        if (tid < rows && (row_loc + j) < n_lim) {
            float tot = s_red[j][tid][0] + s_red[j][tid][1] + s_red[j][tid][2] + s_red[j][tid][3]
                      + s_red[j][tid][4] + s_red[j][tid][5] + s_red[j][tid][6] + s_red[j][tid][7];
            yout[static_cast<size_t>(tid) * n_lim + row_loc + j] = tot * scv[row_loc + j];
        }
    }
}

int main(int argc, char** argv) {
    uint32_t rows = (argc > 1) ? (uint32_t)atoi(argv[1]) : 1u;
    const uint32_t ND = 256, NI = 16, K = 8192;
    hipSetDevice(0);
    std::vector<uint8_t> wd((size_t)ND * K), wi((size_t)NI * K);
    std::vector<float> sd(ND), si(NI), xh((size_t)8 * K);
    srand(1234);
    for (auto& v : wd) v = (uint8_t)(rand() & 0x7E);
    for (auto& v : wi) v = (uint8_t)(rand() & 0x7E);
    for (auto& v : sd) v = 0.001f * (float)(rand() % 1000) / 1000.0f;
    for (auto& v : si) v = 0.001f * (float)(rand() % 1000) / 1000.0f;
    for (auto& v : xh) v = ((float)rand() / RAND_MAX - 0.5f) * 0.02f;

    uint8_t *dwd, *dwi; float *dsd, *dsi, *dx, *dyd, *dyi, *dyd2, *dyi2;
    hipMalloc(&dwd, wd.size()); hipMalloc(&dwi, wi.size());
    hipMalloc(&dsd, sd.size()*4); hipMalloc(&dsi, si.size()*4);
    hipMalloc(&dx, xh.size()*4);
    hipMalloc(&dyd, (size_t)8*ND*4); hipMalloc(&dyi, (size_t)8*NI*4);
    hipMalloc(&dyd2, (size_t)8*ND*4); hipMalloc(&dyi2, (size_t)8*NI*4);
    hipMemcpy(dwd, wd.data(), wd.size(), hipMemcpyHostToDevice);
    hipMemcpy(dwi, wi.data(), wi.size(), hipMemcpyHostToDevice);
    hipMemcpy(dsd, sd.data(), sd.size()*4, hipMemcpyHostToDevice);
    hipMemcpy(dsi, si.data(), si.size()*4, hipMemcpyHostToDevice);
    hipMemcpy(dx, xh.data(), xh.size()*4, hipMemcpyHostToDevice);

    auto launch_base = [&]() {
        smalltide_qwen4_hc_down_inj_fp8_f32<<<ND + NI, 256, 0, 0>>>(dyd, dyi, dx, dwd, dsd, dwi, dsi, rows, ND, NI, K);
    };
    launch_base(); hipDeviceSynchronize();
    std::vector<float> refd((size_t)rows*ND), refi((size_t)rows*NI);
    hipMemcpy(refd.data(), dyd, refd.size()*4, hipMemcpyDeviceToHost);
    hipMemcpy(refi.data(), dyi, refi.size()*4, hipMemcpyDeviceToHost);

    struct Var { std::string name; int kind; };
    std::vector<Var> vars = {{"production",0},{"ilv2",2},{"ilv4",4}};
    auto launch_var = [&](const Var& var) {
        if (var.kind == 0) { launch_base(); return; }
        if (var.kind == 2)
            hc_down_inj_ilv<2><<<ND/2 + NI/2, 256, 0, 0>>>(dyd2, dyi2, dx, dwd, dsd, dwi, dsi, rows, ND, NI, K);
        else
            hc_down_inj_ilv<4><<<ND/4 + NI/4, 256, 0, 0>>>(dyd2, dyi2, dx, dwd, dsd, dwi, dsi, rows, ND, NI, K);
    };

    printf("variant,rows,median_us,maxdiff_vs_production\n");
    for (auto& var : vars) {
        launch_var(var); hipDeviceSynchronize();
        auto err = hipGetLastError();
        if (err != hipSuccess) { printf("%s LAUNCH_FAIL %s\n", var.name.c_str(), hipGetErrorString(err)); return 1; }
        double md = 0;
        if (var.kind != 0) {
            std::vector<float> od((size_t)rows*ND), oi((size_t)rows*NI);
            hipMemcpy(od.data(), dyd2, od.size()*4, hipMemcpyDeviceToHost);
            hipMemcpy(oi.data(), dyi2, oi.size()*4, hipMemcpyDeviceToHost);
            for (size_t i=0;i<od.size();++i) { double d=fabsf(od[i]-refd[i]); if (d>md) { md=d; printf("  down[%zu] got %.6g ref %.6g\n", i, od[i], refd[i]); } }
            for (size_t i=0;i<oi.size();++i) { double d=fabsf(oi[i]-refi[i]); if (d>md) { md=d; printf("  inj[%zu] got %.6g ref %.6g\n", i, oi[i], refi[i]); } }
        }
        std::vector<float> times;
        hipEvent_t a,b; hipEventCreate(&a); hipEventCreate(&b);
        const int ITERS = 300;
        for (int rep = 0; rep < 7; ++rep) {
            hipEventRecord(a,0);
            for (int i=0;i<ITERS;++i) launch_var(var);
            hipEventRecord(b,0); hipEventSynchronize(b);
            float ms; hipEventElapsedTime(&ms,a,b); times.push_back(ms*1000.0f/ITERS);
        }
        std::sort(times.begin(), times.end());
        printf("%s,%u,%.2f,%.3g\n", var.name.c_str(), rows, times[times.size()/2], md);
        fflush(stdout);
    }
    return 0;
}
