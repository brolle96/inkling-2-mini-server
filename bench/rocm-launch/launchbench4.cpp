// What does a device-to-device copy cost inside a recorded launch list (HIP graph), against a kernel that does the same copy?
// The engine's one-token lists hold copies issued as hipMemcpyAsync (CONT / CPY of contiguous tensors, the argsort scratch copy).
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <vector>

__global__ void k_add(float * x, int n, float a) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] += a;
    }
}
__global__ void k_copy(const int * src, int * dst, size_t n) {
    const size_t i = (size_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = src[i];
    }
}
static double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
#define CHK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s failed: %s\n", #x, hipGetErrorString(e_)); exit(1); } } while (0)

static hipStream_t s1;

// N steps issued by `issue`, mixed 1:1 with a tiny kernel so the list looks like the engine's; returns us per step (the tiny kernels' share removed by the caller)
static double run(const char * name, int N, int reps, bool graph, const std::function<void(int)> & issue) {
    double best = 1e30;
    if (graph) {
        hipGraph_t g = nullptr;
        hipGraphExec_t ge = nullptr;
        CHK(hipStreamBeginCapture(s1, hipStreamCaptureModeGlobal));
        for (int i = 0; i < N; i++) issue(i);
        CHK(hipStreamEndCapture(s1, &g));
        CHK(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        for (int r = 0; r < 3; r++) { CHK(hipGraphLaunch(ge, s1)); CHK(hipStreamSynchronize(s1)); }
        for (int r = 0; r < reps; r++) {
            const double t0 = now_us();
            CHK(hipGraphLaunch(ge, s1));
            CHK(hipStreamSynchronize(s1));
            const double t = (now_us() - t0)/N;
            if (t < best) best = t;
        }
        CHK(hipGraphExecDestroy(ge));
        CHK(hipGraphDestroy(g));
    } else {
        for (int r = 0; r < reps + 3; r++) {
            const double t0 = now_us();
            for (int i = 0; i < N; i++) issue(i);
            CHK(hipStreamSynchronize(s1));
            const double t = (now_us() - t0)/N;
            if (r >= 3 && t < best) best = t;
        }
    }
    printf("  %-58s %-9s %7.2f us per step\n", name, graph ? "recorded" : "plain", best);
    return best;
}

int main() {
    const int n = 2560, N = 400, reps = 20;
    const size_t small = 12, big = 3u*1024*1024/4;   // 48 bytes and 3 MiB, in ints
    float * x;
    int * a, * b;
    CHK(hipStreamCreate(&s1));
    CHK(hipMalloc(&x, n*sizeof(float)));
    CHK(hipMemset(x, 0, n*sizeof(float)));
    CHK(hipMalloc(&a, 64*big*sizeof(int)));   // 192 MiB each: the big copies walk through it, so they are not cache-hot
    CHK(hipMalloc(&b, 64*big*sizeof(int)));
    CHK(hipMemset(a, 1, 64*big*sizeof(int)));
    CHK(hipMemset(b, 2, 64*big*sizeof(int)));
    for (int i = 0; i < 300; i++) hipLaunchKernelGGL(k_add, dim3(10), dim3(256), 0, s1, x, n, 1.0f);
    CHK(hipStreamSynchronize(s1));

    for (bool graph : { false, true }) {
        run("tiny kernel", N, reps, graph, [&](int) { hipLaunchKernelGGL(k_add, dim3(10), dim3(256), 0, s1, x, n, 1.0f); });
        run("copy of 48 bytes, hipMemcpyAsync device to device", N, reps, graph, [&](int i) { CHK(hipMemcpyAsync(b + (i % 64)*big, a + (i % 64)*big, small*sizeof(int), hipMemcpyDeviceToDevice, s1)); });
        run("copy of 48 bytes, a kernel", N, reps, graph, [&](int i) { hipLaunchKernelGGL(k_copy, dim3(1), dim3(64), 0, s1, a + (i % 64)*big, b + (i % 64)*big, small); });
        run("copy of 120 KB, hipMemcpyAsync device to device", N, reps, graph, [&](int i) { CHK(hipMemcpyAsync(b + (i % 64)*big, a + (i % 64)*big, 30000*sizeof(int), hipMemcpyDeviceToDevice, s1)); });
        run("copy of 120 KB, a kernel", N, reps, graph, [&](int i) { hipLaunchKernelGGL(k_copy, dim3((30000 + 255)/256), dim3(256), 0, s1, a + (i % 64)*big, b + (i % 64)*big, (size_t) 30000); });
        run("copy of 3 MiB, hipMemcpyAsync device to device", N, reps, graph, [&](int i) { CHK(hipMemcpyAsync(b + (i % 64)*big, a + (i % 64)*big, big*sizeof(int), hipMemcpyDeviceToDevice, s1)); });
        run("copy of 3 MiB, a kernel", N, reps, graph, [&](int i) { hipLaunchKernelGGL(k_copy, dim3((big + 255)/256), dim3(256), 0, s1, a + (i % 64)*big, b + (i % 64)*big, big); });
        run("tiny kernel, then copy of 48 bytes by hipMemcpyAsync (pair)", N, reps, graph, [&](int i) {
            hipLaunchKernelGGL(k_add, dim3(10), dim3(256), 0, s1, x, n, 1.0f);
            CHK(hipMemcpyAsync(b + (i % 64)*big, a + (i % 64)*big, small*sizeof(int), hipMemcpyDeviceToDevice, s1)); });
        run("tiny kernel, then copy of 48 bytes by a kernel (pair)", N, reps, graph, [&](int i) {
            hipLaunchKernelGGL(k_add, dim3(10), dim3(256), 0, s1, x, n, 1.0f);
            hipLaunchKernelGGL(k_copy, dim3(1), dim3(64), 0, s1, a + (i % 64)*big, b + (i % 64)*big, small); });
        run("hipMemsetAsync of 10 KB", N, reps, graph, [&](int i) { CHK(hipMemsetAsync(b + (i % 64)*big, 0, 10240, s1)); });
    }
    return 0;
}
