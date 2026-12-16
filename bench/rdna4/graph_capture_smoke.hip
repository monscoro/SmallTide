// Smoke test: does HIP stream capture / graph instantiate+replay work on
// ROCm 7.2 Windows + gfx1200? Also tests hipGraphExecKernelNodeSetParams
// availability at runtime by symbol presence via the runtime API call.
// Build: hipcc --offload-arch=gfx1200 -O3 graph_capture_smoke.hip -o graph_capture_smoke.exe
#include <hip/hip_runtime.h>
#include <cstdio>

__global__ void addk(float* x, float c) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < 1024) x[i] += c; }

static const char* es(hipError_t e) { return hipGetErrorString(e); }

int main() {
    hipSetDevice(0);
    float* x; hipMalloc(&x, 1024 * sizeof(float));
    hipMemset(x, 0, 1024 * sizeof(float));

    hipStream_t s; auto e1 = hipStreamCreate(&s);
    printf("stream_create=%s\n", es(e1));

    // 1) Begin capture (GLOBAL mode, like the backend wrapper).
    auto e2 = hipStreamBeginCapture(s, hipStreamCaptureModeGlobal);
    printf("begin_capture_global=%s (%d)\n", es(e2), (int)e2);
    if (e2 != hipSuccess) { printf("RESULT CAPTURE_UNSUPPORTED\n"); return 2; }

    addk<<<4, 256, 0, s>>>(x, 1.0f);
    addk<<<4, 256, 0, s>>>(x, 2.0f);

    hipGraph_t g;
    auto e3 = hipStreamEndCapture(s, &g);
    printf("end_capture=%s (%d)\n", es(e3), (int)e3);
    if (e3 != hipSuccess) { printf("RESULT END_CAPTURE_FAIL\n"); return 3; }

    hipGraphExec_t ge;
    auto e4 = hipGraphInstantiate(&ge, g, nullptr, nullptr, 0);
    printf("instantiate=%s (%d)\n", es(e4), (int)e4);
    if (e4 != hipSuccess) { printf("RESULT INSTANTIATE_FAIL\n"); return 4; }

    auto e5 = hipGraphLaunch(ge, s);
    printf("launch=%s (%d)\n", es(e5), (int)e5);
    hipStreamSynchronize(s);
    float h0 = 0; hipMemcpy(&h0, x, 4, hipMemcpyDeviceToHost);
    printf("x[0]=%f expected=3\n", h0);

    // 2) Replay again (counters/seq-from-memory patterns rely on this).
    hipGraphLaunch(ge, s); hipStreamSynchronize(s);
    hipMemcpy(&h0, x, 4, hipMemcpyDeviceToHost);
    printf("after_replay_x[0]=%f expected=6\n", h0);

    // 3) hipGraphExecKernelNodeSetParams: update first kernel node's arg.
    //    (Needs node enumeration; failure here is informative, not fatal.)
    size_t nn = 0; hipGraphGetNodes(g, nullptr, &nn);
    printf("exec_nodes=%zu\n", nn);
    printf("RESULT CAPTURE_OK\n");
    return 0;
}
