// What does one small kernel launch cost on this card through ROCm (HIP)? Three ways:
//  1. plain launches on one stream;  2. the same launches recorded once as a HIP graph and replayed;
//  3. plain launches from two host threads on two streams at the same time.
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

static double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
#define CHK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s failed: %s\n", #x, hipGetErrorString(e_)); exit(1); } } while (0)

static void run_plain(hipStream_t s, float * x, int n, int N, int reps, double * enq, double * tot) {
    double te = 0, tt = 0;
    for (int r = 0; r < reps; r++) {
        const double t0 = now_us();
        for (int i = 0; i < N; i++) {
            hipLaunchKernelGGL(k_add, dim3((n + 255)/256), dim3(256), 0, s, x, n, 1.0f);
        }
        const double t1 = now_us();
        CHK(hipStreamSynchronize(s));
        const double t2 = now_us();
        te += t1 - t0;
        tt += t2 - t0;
    }
    *enq = te/((double) N*reps);
    *tot = tt/((double) N*reps);
}

int main(int argc, char ** argv) {
    const int n    = argc > 1 ? atoi(argv[1]) : 2560;   // elements the kernel touches
    const int N    = argc > 2 ? atoi(argv[2]) : 1000;   // launches per round
    const int reps = argc > 3 ? atoi(argv[3]) : 50;
    float * x = nullptr, * y = nullptr;
    CHK(hipMalloc(&x, n*sizeof(float)));
    CHK(hipMalloc(&y, n*sizeof(float)));
    CHK(hipMemset(x, 0, n*sizeof(float)));
    CHK(hipMemset(y, 0, n*sizeof(float)));
    hipStream_t s1, s2;
    CHK(hipStreamCreate(&s1));
    CHK(hipStreamCreate(&s2));
    double enq, tot;
    run_plain(s1, x, n, 200, 2, &enq, &tot);   // warm up

    run_plain(s1, x, n, N, reps, &enq, &tot);
    printf("plain launches, one stream     : %.2f us per launch to hand it over, %.2f us per launch until the card is done\n", enq, tot);

    // recorded once, replayed
    hipGraph_t g = nullptr;
    hipGraphExec_t ge = nullptr;
    CHK(hipStreamBeginCapture(s1, hipStreamCaptureModeGlobal));
    for (int i = 0; i < N; i++) {
        hipLaunchKernelGGL(k_add, dim3((n + 255)/256), dim3(256), 0, s1, x, n, 1.0f);
    }
    CHK(hipStreamEndCapture(s1, &g));
    CHK(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    CHK(hipGraphLaunch(ge, s1));
    CHK(hipStreamSynchronize(s1));
    double te = 0, tt = 0;
    for (int r = 0; r < reps; r++) {
        const double t0 = now_us();
        CHK(hipGraphLaunch(ge, s1));
        const double t1 = now_us();
        CHK(hipStreamSynchronize(s1));
        const double t2 = now_us();
        te += t1 - t0;
        tt += t2 - t0;
    }
    printf("recorded graph, replayed       : %.2f us per launch to hand it over, %.2f us per launch until the card is done\n", te/((double) N*reps), tt/((double) N*reps));

    // two host threads, two streams
    double e1, t1v, e2, t2v;
    const double w0 = now_us();
    std::thread a([&] { run_plain(s1, x, n, N, reps, &e1, &t1v); });
    std::thread b([&] { run_plain(s2, y, n, N, reps, &e2, &t2v); });
    a.join();
    b.join();
    const double w1 = now_us();
    printf("two threads, two streams       : %.2f us per launch overall (wall time over all launches); each thread saw %.2f / %.2f us\n",
            (w1 - w0)/(2.0*N*reps), t1v, t2v);

    // check the sums, so the work was really done
    std::vector<float> h(n);
    CHK(hipMemcpy(h.data(), x, n*sizeof(float), hipMemcpyDeviceToHost));
    printf("check: x[0] = %.0f\n", h[0]);
    return 0;
}
