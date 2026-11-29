// Does the "any order" launch flag (no wait for the kernel before it) make small launches cheaper on this card?
#include <hip/hip_runtime.h>
#include <hip/hip_ext.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

__global__ void k_add(float * x, int n, float a) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] += a;
    }
}
// y = x + 1 (reads one buffer, writes another): a dependent chain shows whether kernels really overlap
__global__ void k_step(const float * x, float * y, int n) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = x[i] + 1.0f;
    }
}
static double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
#define CHK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s failed: %s\n", #x, hipGetErrorString(e_)); exit(1); } } while (0)

int main(int argc, char ** argv) {
    const int n = argc > 1 ? atoi(argv[1]) : 2560;
    const int N = 1200, reps = 40, NB = 6;
    float * x[NB];
    for (int k = 0; k < NB; k++) {
        CHK(hipMalloc(&x[k], n*sizeof(float)));
        CHK(hipMemset(x[k], 0, n*sizeof(float)));
    }
    hipStream_t s;
    CHK(hipStreamCreate(&s));
    const dim3 grid((n + 255)/256), block(256);
    for (int i = 0; i < 400; i++) hipLaunchKernelGGL(k_add, grid, block, 0, s, x[i % NB], n, 1.0f);
    CHK(hipStreamSynchronize(s));

    // 1. plain launches, each on another buffer than the one before (independent of each other)
    double t0 = now_us();
    for (int r = 0; r < reps; r++) {
        for (int i = 0; i < N; i++) hipLaunchKernelGGL(k_add, grid, block, 0, s, x[i % NB], n, 1.0f);
        CHK(hipStreamSynchronize(s));
    }
    printf("plain launches, independent buffers            : %.2f us per launch\n", (now_us() - t0)/((double) N*reps));

    // 2. every launch "any order"
    t0 = now_us();
    for (int r = 0; r < reps; r++) {
        for (int i = 0; i < N; i++) hipExtLaunchKernelGGL(k_add, grid, block, 0, s, nullptr, nullptr, hipExtAnyOrderLaunch, x[i % NB], n, 1.0f);
        CHK(hipStreamSynchronize(s));
    }
    printf("all launches 'any order'                       : %.2f us per launch\n", (now_us() - t0)/((double) N*reps));

    // 3. groups of W: the first waits (plain), the other W-1 are 'any order'
    for (int W : { 2, 3, 4, 6 }) {
        t0 = now_us();
        for (int r = 0; r < reps; r++) {
            for (int i = 0; i < N; i++) {
                if (i % W == 0) {
                    hipLaunchKernelGGL(k_add, grid, block, 0, s, x[i % W], n, 1.0f);
                } else {
                    hipExtLaunchKernelGGL(k_add, grid, block, 0, s, nullptr, nullptr, hipExtAnyOrderLaunch, x[i % W], n, 1.0f);
                }
            }
            CHK(hipStreamSynchronize(s));
        }
        printf("groups of %d (1 waits, %d 'any order')            : %.2f us per launch\n", W, W - 1, (now_us() - t0)/((double) N*reps));
    }

    // 4. the sums must be right in every case above (each buffer got the same number of +1 in every round)
    std::vector<float> h(n);
    CHK(hipMemcpy(h.data(), x[0], n*sizeof(float), hipMemcpyDeviceToHost));
    printf("check: x[0][0] = %.0f, x[0][n-1] = %.0f\n", h[0], h[n - 1]);

    // 5. a DEPENDENT chain launched 'any order' on purpose: a -> b -> a -> b ... If kernels overlap, the result is wrong.
    int wrong = 0;
    const int L = 200;
    for (int r = 0; r < 200; r++) {
        CHK(hipMemset(x[0], 0, n*sizeof(float)));
        CHK(hipMemset(x[1], 0, n*sizeof(float)));
        CHK(hipStreamSynchronize(s));
        for (int i = 0; i < L; i++) {
            hipExtLaunchKernelGGL(k_step, grid, block, 0, s, nullptr, nullptr, hipExtAnyOrderLaunch, (const float *) x[i & 1], x[(i + 1) & 1], n);
        }
        CHK(hipStreamSynchronize(s));
        CHK(hipMemcpy(h.data(), x[0], n*sizeof(float), hipMemcpyDeviceToHost));
        bool ok = true;
        for (int i = 0; i < n; i++) {
            if (h[i] != (float) L) { ok = false; break; }
        }
        wrong += ok ? 0 : 1;
    }
    printf("dependent chain launched 'any order' on purpose: wrong result in %d of 200 rounds (wrong = the kernels really overlapped)\n", wrong);
    return 0;
}
