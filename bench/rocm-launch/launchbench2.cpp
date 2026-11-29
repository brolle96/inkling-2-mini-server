// More launch-cost checks on this card (ROCm / HIP):
//  A. K host threads on K streams at once (how far does it scale?)
//  B. one host thread spreading independent launches round-robin over K streams
//  C. the cost of a cross-stream dependency: event recorded on stream 1, stream 2 waits for it (fork) and back (join)
//  D. a chain of launches where each kernel does real memory work (a 3.3 MB read), one stream against two
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

__global__ void k_add(float * x, int n, float a) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] += a;
    }
}
// reads m bytes (as ints) and writes n sums: stands in for a small matrix product
__global__ void k_read(const int * w, int per, float * y, int n) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) {
        int s = 0;
        const int * p = w + (size_t) i*per;
        for (int j = 0; j < per; j++) {
            s += p[j];
        }
        y[i] = (float) s;
    }
}
static double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
#define CHK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s failed: %s\n", #x, hipGetErrorString(e_)); exit(1); } } while (0)

int main(int argc, char ** argv) {
    const int n = 2560, N = 1000, reps = 30;
    const int KMAX = 8;
    float * x[KMAX];
    hipStream_t s[KMAX];
    for (int k = 0; k < KMAX; k++) {
        CHK(hipMalloc(&x[k], n*sizeof(float)));
        CHK(hipMemset(x[k], 0, n*sizeof(float)));
        CHK(hipStreamCreate(&s[k]));
    }
    for (int i = 0; i < 300; i++) {
        for (int k = 0; k < KMAX; k++) hipLaunchKernelGGL(k_add, dim3(10), dim3(256), 0, s[k], x[k], n, 1.0f);
    }
    for (int k = 0; k < KMAX; k++) CHK(hipStreamSynchronize(s[k]));

    printf("A. K host threads, K streams (us per launch overall):");
    for (int K : { 1, 2, 3, 4, 6, 8 }) {
        const double t0 = now_us();
        std::vector<std::thread> th;
        for (int k = 0; k < K; k++) {
            th.emplace_back([&, k] {
                for (int r = 0; r < reps; r++) {
                    for (int i = 0; i < N; i++) hipLaunchKernelGGL(k_add, dim3(10), dim3(256), 0, s[k], x[k], n, 1.0f);
                    CHK(hipStreamSynchronize(s[k]));
                }
            });
        }
        for (auto & t : th) t.join();
        printf("  K=%d: %.2f", K, (now_us() - t0)/((double) K*N*reps));
    }
    printf("\n");

    printf("B. ONE host thread, launches spread over K streams (us per launch overall):");
    for (int K : { 1, 2, 3, 4, 6, 8 }) {
        const double t0 = now_us();
        for (int r = 0; r < reps; r++) {
            for (int i = 0; i < N; i++) hipLaunchKernelGGL(k_add, dim3(10), dim3(256), 0, s[i % K], x[i % K], n, 1.0f);
            for (int k = 0; k < K; k++) CHK(hipStreamSynchronize(s[k]));
        }
        printf("  K=%d: %.2f", K, (now_us() - t0)/((double) N*reps));
    }
    printf("\n");

    // C. fork / join through events: per round, stream 0 runs 1 kernel, records an event; stream 1 waits for it, runs 1 kernel,
    // records an event; stream 0 waits for that. Compare with the same 2 kernels on stream 0 alone.
    {
        hipEvent_t e0, e1;
        CHK(hipEventCreateWithFlags(&e0, hipEventDisableTiming));
        CHK(hipEventCreateWithFlags(&e1, hipEventDisableTiming));
        const int R = 20000;
        double t0 = now_us();
        for (int i = 0; i < R; i++) {
            hipLaunchKernelGGL(k_add, dim3(10), dim3(256), 0, s[0], x[0], n, 1.0f);
            hipLaunchKernelGGL(k_add, dim3(10), dim3(256), 0, s[0], x[0], n, 1.0f);
        }
        CHK(hipStreamSynchronize(s[0]));
        const double plain = (now_us() - t0)/R;
        t0 = now_us();
        for (int i = 0; i < R; i++) {
            hipLaunchKernelGGL(k_add, dim3(10), dim3(256), 0, s[0], x[0], n, 1.0f);
            CHK(hipEventRecord(e0, s[0]));
            CHK(hipStreamWaitEvent(s[1], e0, 0));
            hipLaunchKernelGGL(k_add, dim3(10), dim3(256), 0, s[1], x[0], n, 1.0f);
            CHK(hipEventRecord(e1, s[1]));
            CHK(hipStreamWaitEvent(s[0], e1, 0));
        }
        CHK(hipStreamSynchronize(s[0]));
        CHK(hipStreamSynchronize(s[1]));
        const double fj = (now_us() - t0)/R;
        printf("C. two kernels in a row on one stream: %.2f us; the same with a hand-over to a second stream and back (2 events, 2 waits): %.2f us -> one fork + join costs about %.2f us\n",
                plain, fj, fj - plain);
    }

    // D. kernels with real memory work: 3.3 MB read each (2560 outputs x 320 ints), chains on one stream against two streams
    {
        const int per = 320, rows = 2560;
        int * w[2];
        float * y[2];
        for (int k = 0; k < 2; k++) {
            CHK(hipMalloc(&w[k], (size_t) rows*per*sizeof(int)));
            CHK(hipMemset(w[k], 1, (size_t) rows*per*sizeof(int)));
            CHK(hipMalloc(&y[k], rows*sizeof(float)));
        }
        for (int i = 0; i < 100; i++) hipLaunchKernelGGL(k_read, dim3(10), dim3(256), 0, s[0], w[0], per, y[0], rows);
        CHK(hipStreamSynchronize(s[0]));
        const int R = 20000;
        double t0 = now_us();
        for (int i = 0; i < R; i++) hipLaunchKernelGGL(k_read, dim3(10), dim3(256), 0, s[0], w[i & 1], per, y[i & 1], rows);
        CHK(hipStreamSynchronize(s[0]));
        const double one = (now_us() - t0)/R;
        t0 = now_us();
        for (int i = 0; i < R; i++) hipLaunchKernelGGL(k_read, dim3(10), dim3(256), 0, s[i & 1], w[i & 1], per, y[i & 1], rows);
        CHK(hipStreamSynchronize(s[0]));
        CHK(hipStreamSynchronize(s[1]));
        const double two = (now_us() - t0)/R;
        printf("D. a 3.3 MB read per kernel: one stream %.2f us per kernel (%.0f GB/s), alternating over two streams %.2f us per kernel overall\n",
                one, 3.2768e-3/(one*1e-6)/1e0/1000.0*1000.0/1000.0, two);
    }
    return 0;
}
