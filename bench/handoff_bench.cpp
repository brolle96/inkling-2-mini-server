// How long does it take to hand 120 KB (a layer's expert outputs) from the processor to the AMD card, and 20 KB back?
// Compares the runtime's copy calls with a kernel that reads or writes page-locked host memory directly.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

__global__ void k_copy(const float * src, float * dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { dst[i] = src[i]; }
}
__global__ void k_touch(float * dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { dst[i] += 1.0f; }
}
static double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { printf("FAILED %s: %s\n", #x, hipGetErrorString(e_)); return 1; } } while (0)

template <typename F> static void bench(const char * name, F f, int reps = 3000) {
    std::vector<double> t(reps);
    for (int i = 0; i < 200; ++i) { f(); }
    for (int i = 0; i < reps; ++i) { const double t0 = now_us(); f(); t[i] = now_us() - t0; }
    std::sort(t.begin(), t.end());
    printf("  %-74s median %6.1f us   90%% %6.1f us\n", name, t[reps / 2], t[reps * 9 / 10]);
}

int main(int argc, char ** argv) {
    const int n = argc > 1 ? atoi(argv[1]) : 30720;   // floats: 6 experts x 5120 = 120 KB
    const size_t bytes = (size_t) n * sizeof(float);
    CHECK(hipSetDevice(0));
    hipDeviceProp_t prop; CHECK(hipGetDeviceProperties(&prop, 0));
    printf("device 0: %s, %d floats = %zu KB\n", prop.name, n, bytes / 1024);
    float * dev = nullptr, * dev2 = nullptr, * pinned = nullptr, * mapped = nullptr;
    CHECK(hipMalloc(&dev, bytes)); CHECK(hipMalloc(&dev2, bytes));
    float * pageable = (float *) aligned_alloc(4096, bytes);
    CHECK(hipHostMalloc(&pinned, bytes, hipHostMallocDefault));
    hipError_t em = hipHostMalloc(&mapped, bytes, hipHostMallocMapped);
    if (em != hipSuccess) { printf("  (hipHostMallocMapped is refused: %s; using the default page-locked buffer for the kernels)\n", hipGetErrorString(em)); mapped = pinned; }
    for (int i = 0; i < n; ++i) { pageable[i] = pinned[i] = (float) i; mapped[i] = (float) i; }
    hipStream_t st; CHECK(hipStreamCreate(&st));
    const dim3 block(256), grid((n + 255) / 256);

    bench("an empty step: one small kernel on the card + wait", [&] { hipLaunchKernelGGL(k_touch, grid, block, 0, st, dev2, n); hipStreamSynchronize(st); });
    bench("processor -> card: copy call from ordinary memory (waits)", [&] { hipMemcpy(dev, pageable, bytes, hipMemcpyHostToDevice); });
    bench("processor -> card: copy call from page-locked memory (waits)", [&] { hipMemcpy(dev, pinned, bytes, hipMemcpyHostToDevice); });
    bench("processor -> card: queued copy from page-locked memory + wait", [&] { hipMemcpyAsync(dev, pinned, bytes, hipMemcpyHostToDevice, st); hipStreamSynchronize(st); });
    bench("processor -> card: queued copy, then a kernel that uses it + wait", [&] { hipMemcpyAsync(dev, pinned, bytes, hipMemcpyHostToDevice, st); hipLaunchKernelGGL(k_touch, grid, block, 0, st, dev, n); hipStreamSynchronize(st); });
    bench("processor -> card: a KERNEL reads the page-locked memory itself + wait", [&] { hipLaunchKernelGGL(k_copy, grid, block, 0, st, (const float *) mapped, dev, n); hipStreamSynchronize(st); });
    // was the data really read?
    std::vector<float> back(n); CHECK(hipMemcpy(back.data(), dev, bytes, hipMemcpyDeviceToHost));
    int bad = 0; for (int i = 0; i < n; ++i) { bad += back[i] != (float) i; }
    printf("  check of the kernel's direct read: %d wrong values of %d\n", bad, n);

    const size_t small = 20480;   // the router's ids and input for the processor: 20 KB
    bench("card -> processor: copy call of 20 KB to page-locked memory (waits)", [&] { hipMemcpy(pinned, dev, small, hipMemcpyDeviceToHost); });
    bench("card -> processor: queued copy of 20 KB + wait", [&] { hipMemcpyAsync(pinned, dev, small, hipMemcpyDeviceToHost, st); hipStreamSynchronize(st); });
    bench("card -> processor: a KERNEL writes 20 KB into page-locked memory + wait", [&] { hipLaunchKernelGGL(k_copy, dim3(20), block, 0, st, (const float *) dev, mapped, (int) (small / 4)); hipStreamSynchronize(st); });
    return 0;
}
