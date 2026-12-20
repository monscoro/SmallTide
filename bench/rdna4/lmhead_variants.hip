// Variant A/B for smalltide_qwen4_lmhead_argmax_f32 (HIP, gfx1200).
// NOTE (2026-12-20): production now contains this interleave, but restructured for
// the k_cols<=4096 contract (weights loaded per chunk inside the loop, V chosen by
// rows and k_cols). This file keeps the original preload-all variant for reference;
// the current numbers come from bench/rdna4/lmhead_bench.hip against origin/main.
// V-interleave: process V vocab rows per warp iteration, loading x once and
// reusing it for all V rows (same per-row FMA grouping / wave32_sum as the
// baseline kernel). Prefetch: double-buffer the next row's weights.
// Build: hipcc --offload-arch=gfx1200 -O3 -ffast-math bench/rdna4/lmhead_variants.hip -o lmhead_variants.exe
// Run: lmhead_variants.exe [rows]
#include "../../crates/smalltide-backend-hip/kernels/core_ops.hip"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <string>

template <int V>
__global__ void lmhead_interleave(
    float* __restrict__ part_val, uint32_t* __restrict__ part_idx,
    const float* __restrict__ x, const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scales,
    uint32_t rows, uint32_t vocab, uint32_t k_cols, uint32_t chunk_cols
) {
    if (rows == 0u || rows > 8u || k_cols == 0u || k_cols > 2048u || (k_cols & 15u) != 0u ||
        chunk_cols < 4u || (chunk_cols & 3u) != 0u) return;
    uint32_t chunk = blockIdx.x;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t per_warp = chunk_cols >> 2;
    uint32_t v_base = chunk * chunk_cols + warp * per_warp;
    uint32_t v_end = min(v_base + per_warp, vocab);
    uint32_t n_chunks = (vocab + chunk_cols - 1u) / chunk_cols;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    uint32_t k16 = k_cols >> 4;

    float best_val[8]; uint32_t best_idx[8];
    #pragma unroll
    for (uint32_t r = 0u; r < 8u; ++r) { best_val[r] = -3.4028235e38f; best_idx[r] = 0u; }

    auto load_wv = [&](uint32_t v, uint4 wv[4]) {
        const uint4* w4 = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(v) * k_cols);
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            uint32_t c = lane + i * 32u;
            wv[i] = (c < k16) ? w4[c] : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    uint32_t v = v_base;
    for (; v + V <= v_end; v += V) {
        uint4 wv[V][4];
        float scw[V];
        #pragma unroll
        for (int s = 0; s < V; ++s) { load_wv(v + s, wv[s]); scw[s] = row_scales[v + s]; }
        for (uint32_t r = 0u; r < rows; ++r) {
            const float4* xr = x4 + static_cast<size_t>(r) * (k_cols >> 2);
            float acc[V][4];
            #pragma unroll
            for (int s = 0; s < V; ++s)
                #pragma unroll
                for (int j = 0; j < 4; ++j) acc[s][j] = 0.0f;
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                uint32_t c = lane + i * 32u;
                if (c >= k16) break;
                uint32_t base4 = c << 2;
                float4 xv0 = xr[base4 + 0], xv1 = xr[base4 + 1], xv2 = xr[base4 + 2], xv3 = xr[base4 + 3];
                #pragma unroll
                for (int s = 0; s < V; ++s) {
                    float4 f0 = decode_fp8x4(wv[s][i].x), f1 = decode_fp8x4(wv[s][i].y);
                    float4 f2 = decode_fp8x4(wv[s][i].z), f3 = decode_fp8x4(wv[s][i].w);
                    // Same per-row accumulation order as the baseline kernel.
                    acc[s][0] = fmaf(f0.x, xv0.x, acc[s][0]); acc[s][0] = fmaf(f0.y, xv0.y, acc[s][0]); acc[s][0] = fmaf(f0.z, xv0.z, acc[s][0]); acc[s][0] = fmaf(f0.w, xv0.w, acc[s][0]);
                    acc[s][1] = fmaf(f1.x, xv1.x, acc[s][1]); acc[s][1] = fmaf(f1.y, xv1.y, acc[s][1]); acc[s][1] = fmaf(f1.z, xv1.z, acc[s][1]); acc[s][1] = fmaf(f1.w, xv1.w, acc[s][1]);
                    acc[s][2] = fmaf(f2.x, xv2.x, acc[s][2]); acc[s][2] = fmaf(f2.y, xv2.y, acc[s][2]); acc[s][2] = fmaf(f2.z, xv2.z, acc[s][2]); acc[s][2] = fmaf(f2.w, xv2.w, acc[s][2]);
                    acc[s][3] = fmaf(f3.x, xv3.x, acc[s][3]); acc[s][3] = fmaf(f3.y, xv3.y, acc[s][3]); acc[s][3] = fmaf(f3.z, xv3.z, acc[s][3]); acc[s][3] = fmaf(f3.w, xv3.w, acc[s][3]);
                }
            }
            #pragma unroll
            for (int s = 0; s < V; ++s) {
                float logit = wave32_sum((acc[s][0] + acc[s][1]) + (acc[s][2] + acc[s][3])) * scw[s];
                if (lane == 0u && logit > best_val[r]) { best_val[r] = logit; best_idx[r] = v + (uint32_t)s; }
            }
        }
    }
    for (; v < v_end; ++v) {
        uint4 wv[4]; load_wv(v, wv);
        float sc_w = row_scales[v];
        for (uint32_t r = 0u; r < rows; ++r) {
            const float4* xr = x4 + static_cast<size_t>(r) * (k_cols >> 2);
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                uint32_t c = lane + i * 32u;
                if (c >= k16) break;
                uint32_t base4 = c << 2;
                float4 xv0 = xr[base4 + 0], xv1 = xr[base4 + 1], xv2 = xr[base4 + 2], xv3 = xr[base4 + 3];
                float4 f0 = decode_fp8x4(wv[i].x), f1 = decode_fp8x4(wv[i].y), f2 = decode_fp8x4(wv[i].z), f3 = decode_fp8x4(wv[i].w);
                a0 = fmaf(f0.x, xv0.x, a0); a0 = fmaf(f0.y, xv0.y, a0); a0 = fmaf(f0.z, xv0.z, a0); a0 = fmaf(f0.w, xv0.w, a0);
                a1 = fmaf(f1.x, xv1.x, a1); a1 = fmaf(f1.y, xv1.y, a1); a1 = fmaf(f1.z, xv1.z, a1); a1 = fmaf(f1.w, xv1.w, a1);
                a2 = fmaf(f2.x, xv2.x, a2); a2 = fmaf(f2.y, xv2.y, a2); a2 = fmaf(f2.z, xv2.z, a2); a2 = fmaf(f2.w, xv2.w, a2);
                a3 = fmaf(f3.x, xv3.x, a3); a3 = fmaf(f3.y, xv3.y, a3); a3 = fmaf(f3.z, xv3.z, a3); a3 = fmaf(f3.w, xv3.w, a3);
            }
            float logit = wave32_sum((a0 + a1) + (a2 + a3)) * sc_w;
            if (lane == 0u && logit > best_val[r]) { best_val[r] = logit; best_idx[r] = v; }
        }
    }

    __shared__ float s_val[8][4];
    __shared__ uint32_t s_idx[8][4];
    if (lane == 0u) {
        for (uint32_t r = 0u; r < rows; ++r) { s_val[r][warp] = best_val[r]; s_idx[r][warp] = best_idx[r]; }
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        for (uint32_t r = 0u; r < rows; ++r) {
            float bv = s_val[r][0]; uint32_t bi = s_idx[r][0];
            for (uint32_t w = 1u; w < 4u; ++w) if (s_val[r][w] > bv) { bv = s_val[r][w]; bi = s_idx[r][w]; }
            part_val[static_cast<size_t>(r) * n_chunks + chunk] = bv;
            part_idx[static_cast<size_t>(r) * n_chunks + chunk] = bi;
        }
    }
}

__global__ void lmhead_prefetch(
    float* __restrict__ part_val, uint32_t* __restrict__ part_idx,
    const float* __restrict__ x, const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scales,
    uint32_t rows, uint32_t vocab, uint32_t k_cols, uint32_t chunk_cols
) {
    if (rows == 0u || rows > 8u || k_cols == 0u || k_cols > 2048u || (k_cols & 15u) != 0u ||
        chunk_cols < 4u || (chunk_cols & 3u) != 0u) return;
    uint32_t chunk = blockIdx.x;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t per_warp = chunk_cols >> 2;
    uint32_t v_base = chunk * chunk_cols + warp * per_warp;
    uint32_t v_end = min(v_base + per_warp, vocab);
    uint32_t n_chunks = (vocab + chunk_cols - 1u) / chunk_cols;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    uint32_t k16 = k_cols >> 4;
    float best_val[8]; uint32_t best_idx[8];
    #pragma unroll
    for (uint32_t r = 0u; r < 8u; ++r) { best_val[r] = -3.4028235e38f; best_idx[r] = 0u; }

    auto load_wv = [&](uint32_t v, uint4 wv[4]) {
        const uint4* w4 = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(v) * k_cols);
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            uint32_t c = lane + i * 32u;
            wv[i] = (c < k16) ? w4[c] : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    if (v_base < v_end) {
        uint4 wv_cur[4], wv_nxt[4];
        load_wv(v_base, wv_cur);
        for (uint32_t v = v_base; v < v_end; ++v) {
            const bool has_nxt = (v + 1u < v_end);
            float sc_nxt = 0.0f;
            if (has_nxt) { load_wv(v + 1u, wv_nxt); sc_nxt = row_scales[v + 1u]; }
            float sc_w = row_scales[v];
            for (uint32_t r = 0u; r < rows; ++r) {
                const float4* xr = x4 + static_cast<size_t>(r) * (k_cols >> 2);
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    uint32_t c = lane + i * 32u;
                    if (c >= k16) break;
                    uint32_t base4 = c << 2;
                    float4 xv0 = xr[base4 + 0], xv1 = xr[base4 + 1], xv2 = xr[base4 + 2], xv3 = xr[base4 + 3];
                    float4 f0 = decode_fp8x4(wv_cur[i].x), f1 = decode_fp8x4(wv_cur[i].y), f2 = decode_fp8x4(wv_cur[i].z), f3 = decode_fp8x4(wv_cur[i].w);
                    a0 = fmaf(f0.x, xv0.x, a0); a0 = fmaf(f0.y, xv0.y, a0); a0 = fmaf(f0.z, xv0.z, a0); a0 = fmaf(f0.w, xv0.w, a0);
                    a1 = fmaf(f1.x, xv1.x, a1); a1 = fmaf(f1.y, xv1.y, a1); a1 = fmaf(f1.z, xv1.z, a1); a1 = fmaf(f1.w, xv1.w, a1);
                    a2 = fmaf(f2.x, xv2.x, a2); a2 = fmaf(f2.y, xv2.y, a2); a2 = fmaf(f2.z, xv2.z, a2); a2 = fmaf(f2.w, xv2.w, a2);
                    a3 = fmaf(f3.x, xv3.x, a3); a3 = fmaf(f3.y, xv3.y, a3); a3 = fmaf(f3.z, xv3.z, a3); a3 = fmaf(f3.w, xv3.w, a3);
                }
                float logit = wave32_sum((a0 + a1) + (a2 + a3)) * sc_w;
                if (lane == 0u && logit > best_val[r]) { best_val[r] = logit; best_idx[r] = v; }
            }
            (void)sc_nxt;
            if (has_nxt) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) wv_cur[i] = wv_nxt[i];
            }
        }
    }

    __shared__ float s_val[8][4];
    __shared__ uint32_t s_idx[8][4];
    if (lane == 0u) {
        for (uint32_t r = 0u; r < rows; ++r) { s_val[r][warp] = best_val[r]; s_idx[r][warp] = best_idx[r]; }
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        for (uint32_t r = 0u; r < rows; ++r) {
            float bv = s_val[r][0]; uint32_t bi = s_idx[r][0];
            for (uint32_t w = 1u; w < 4u; ++w) if (s_val[r][w] > bv) { bv = s_val[r][w]; bi = s_idx[r][w]; }
            part_val[static_cast<size_t>(r) * n_chunks + chunk] = bv;
            part_idx[static_cast<size_t>(r) * n_chunks + chunk] = bi;
        }
    }
}

int main(int argc, char** argv) {
    uint32_t rows = (argc > 1) ? (uint32_t)atoi(argv[1]) : 1u;
    const uint32_t VOCAB = 151936, K = 2048, CHUNK = 128;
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

    struct Var { std::string name; int kind; }; // 0=baseline 1=prefetch 2=V2 3=V4 4=V8
    std::vector<Var> vars = {{"baseline",0},{"prefetch",1},{"interleave2",2},{"interleave4",3},{"interleave8",4}};
    auto launch_var = [&](const Var& var) {
        switch (var.kind) {
            case 0: smalltide_qwen4_lmhead_argmax_f32<<<NC,128,0,0>>>(dpv,dpi,dx,dw,dsc,rows,VOCAB,K,CHUNK); break;
            case 1: lmhead_prefetch<<<NC,128,0,0>>>(dpv,dpi,dx,dw,dsc,rows,VOCAB,K,CHUNK); break;
            case 2: lmhead_interleave<2><<<NC,128,0,0>>>(dpv,dpi,dx,dw,dsc,rows,VOCAB,K,CHUNK); break;
            case 3: lmhead_interleave<4><<<NC,128,0,0>>>(dpv,dpi,dx,dw,dsc,rows,VOCAB,K,CHUNK); break;
            case 4: lmhead_interleave<8><<<NC,128,0,0>>>(dpv,dpi,dx,dw,dsc,rows,VOCAB,K,CHUNK); break;
        }
        smalltide_qwen4_argmax_reduce_f32<<<rows,32,0,0>>>(dot,dov,dpv,dpi,rows,NC);
    };

    // Correctness vs baseline outputs.
    launch_var(vars[0]); hipDeviceSynchronize();
    std::vector<uint32_t> ref_tok(rows); std::vector<float> ref_val(rows);
    hipMemcpy(ref_tok.data(), dot, rows*4, hipMemcpyDeviceToHost);
    hipMemcpy(ref_val.data(), dov, rows*4, hipMemcpyDeviceToHost);

    printf("variant,rows,median_us,eff_GBps,tok_match\n");
    for (auto& var : vars) {
        launch_var(var); hipDeviceSynchronize();
        auto err = hipGetLastError();
        if (err != hipSuccess) { printf("%s,LAUNCH_FAIL %s\n", var.name.c_str(), hipGetErrorString(err)); return 1; }
        std::vector<uint32_t> ot(rows); std::vector<float> ov(rows);
        hipMemcpy(ot.data(), dot, rows*4, hipMemcpyDeviceToHost);
        hipMemcpy(ov.data(), dov, rows*4, hipMemcpyDeviceToHost);
        bool ok = (ot == ref_tok);
        double md = 0; for (uint32_t r=0;r<rows;++r) md = std::max(md,(double)fabsf(ov[r]-ref_val[r]));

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
        double gb = (double)VOCAB*K/1e9;
        printf("%s,%u,%.1f,%.1f,%s(maxdiff=%.3g)\n", var.name.c_str(), rows, med, gb/(med*1e-6), ok?"OK":"MISMATCH", md);
        fflush(stdout);
    }
    return 0;
}
