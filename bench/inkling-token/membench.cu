// How fast can the GTX 1660 read memory in one kernel, for buffers the size of Inkling's matrices?
// And what does launching a kernel cost? Build: nvcc -O3 -o membench membench.cu
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA error %s at line %d\n", cudaGetErrorString(e), __LINE__); exit(1); } } while (0)

// every thread reads `per_thread` bytes in 16-byte loads and adds them up; one result per block
__global__ void k_read16(const uint4 * __restrict__ src, unsigned * __restrict__ dst, int words_per_thread) {
    const size_t base = ((size_t) blockIdx.x*blockDim.x + threadIdx.x)*(size_t) words_per_thread;
    unsigned acc = 0;
    for (int i = 0; i < words_per_thread; i++) {
        const uint4 v = src[base + i];
        acc += v.x ^ v.y ^ v.z ^ v.w;
    }
    // reduce inside the warp, one write per warp
    for (int o = 16; o > 0; o >>= 1) { acc += __shfl_xor_sync(0xffffffff, acc, o); }
    if ((threadIdx.x & 31) == 0) { dst[blockIdx.x*(blockDim.x/32) + threadIdx.x/32] = acc; }
}

// a row-wise reader: block b reads row b (row_words 16-byte words), the threads of the block interleaved over the row
__global__ void k_rows(const uint4 * __restrict__ src, unsigned * __restrict__ dst, int row_words, int rows_per_block) {
    unsigned acc = 0;
    for (int r = 0; r < rows_per_block; r++) {
        const uint4 * row = src + ((size_t) blockIdx.x*rows_per_block + r)*(size_t) row_words;
        for (int i = threadIdx.x; i < row_words; i += blockDim.x) {
            const uint4 v = row[i];
            acc += v.x ^ v.y ^ v.z ^ v.w;
        }
    }
    for (int o = 16; o > 0; o >>= 1) { acc += __shfl_xor_sync(0xffffffff, acc, o); }
    if ((threadIdx.x & 31) == 0) { dst[blockIdx.x*(blockDim.x/32) + threadIdx.x/32] = acc; }
}

__global__ void k_empty(unsigned * dst) { if (threadIdx.x == 0 && blockIdx.x == 0) { dst[0] = 1; } }

static double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main() {
    cudaDeviceProp p; CHECK(cudaGetDeviceProperties(&p, 0));
    printf("%s: %d SMs, memory clock n/a\n", p.name, p.multiProcessorCount);
    const size_t total = 256u << 20;
    uint4 * src; unsigned * dst;
    CHECK(cudaMalloc(&src, total)); CHECK(cudaMalloc(&dst, 64u << 20));
    { std::vector<unsigned char> h(total); for (size_t i = 0; i < total; i++) { h[i] = (unsigned char) (i*2654435761u >> 13); } CHECK(cudaMemcpy(src, h.data(), total, cudaMemcpyHostToDevice)); }

    const int reps = 300;
    // launch cost
    for (int w = 0; w < 50; w++) { k_empty<<<1, 32>>>(dst); }
    CHECK(cudaDeviceSynchronize());
    double t0 = now_us();
    for (int r = 0; r < reps; r++) { k_empty<<<1, 32>>>(dst); CHECK(cudaDeviceSynchronize()); }
    printf("empty kernel, waited for each time: %.2f us\n", (now_us() - t0)/reps);
    t0 = now_us();
    for (int r = 0; r < reps*10; r++) { k_empty<<<1, 32>>>(dst); }
    CHECK(cudaDeviceSynchronize());
    printf("empty kernel, 3000 queued then one wait: %.2f us each\n", (now_us() - t0)/(reps*10));

    // flat reader: bytes, threads per block, bytes per thread
    printf("\nflat reader (every thread a contiguous piece):\n");
    for (const size_t mb : { 3, 7, 21, 29, 64 }) {
        for (const int tpb : { 128, 256 }) {
            for (const int words : { 4, 16, 64, 256 }) {
                const size_t bytes = mb << 20;
                const size_t n_threads = bytes/16/words;
                const int n_blocks = (int) (n_threads/tpb);
                if (n_blocks < 1) { continue; }
                const size_t real = (size_t) n_blocks*tpb*words*16;
                // a different window of the 256 MB each time, so nothing is cached
                double best = 1e30, sum = 0;
                for (int r = 0; r < 60; r++) {
                    const size_t off = ((size_t) r*37 % 8)*(total/16/8)/1;
                    const uint4 * s = src + (off + real/16 <= total/16 ? off : 0);
                    CHECK(cudaDeviceSynchronize());
                    const double t1 = now_us();
                    k_read16<<<n_blocks, tpb>>>(s, dst, words);
                    CHECK(cudaDeviceSynchronize());
                    const double dt = now_us() - t1;
                    if (r >= 5) { sum += dt; if (dt < best) { best = dt; } }
                }
                printf("  %3zu MB, %3d threads per block, %4d bytes per thread: %7.1f us (best %7.1f) = %5.0f GB/s (best %5.0f)\n",
                    mb, tpb, words*16, sum/55, best, real/(sum/55)/1e3, real/best/1e3);
            }
        }
    }
    // row reader like a mat-vec: rows of 2448 bytes (q8_0 row of 2304 values), 3072 rows
    printf("\nrow reader (like a matrix times a vector):\n");
    struct rc { int rows, row_bytes; const char * what; };
    for (const rc c : { rc{ 3072, 2448, "q8_0 2304 -> 3072" }, rc{ 1024, 2448, "q8_0 2304 -> 1024" }, rc{ 2304, 3264, "q8_0 3072 -> 2304" }, rc{ 8*2304, 1224, "8 experts q8_0 1152 -> 2304" }, rc{ 8*2304, 1584, "8 experts q5_K 2304 -> 2304" } }) {
        for (const int tpb : { 32, 64, 128, 256 }) {
            for (const int rpb : { 1, 2, 4, 8 }) {
                const int row_words = c.row_bytes/16;
                const int n_blocks = c.rows/rpb;
                const size_t real = (size_t) n_blocks*rpb*row_words*16;
                double best = 1e30, sum = 0;
                for (int r = 0; r < 60; r++) {
                    const size_t off = ((size_t) r*37 % 8)*(total/16/8);
                    CHECK(cudaDeviceSynchronize());
                    const double t1 = now_us();
                    k_rows<<<n_blocks, tpb>>>(src + off, dst, row_words, rpb);
                    CHECK(cudaDeviceSynchronize());
                    const double dt = now_us() - t1;
                    if (r >= 5) { sum += dt; if (dt < best) { best = dt; } }
                }
                printf("  %-28s %3d threads per block, %d rows per block: %7.1f us (best %7.1f) = %5.0f GB/s\n", c.what, tpb, rpb, sum/55, best, real/(sum/55)/1e3);
            }
        }
    }
    return 0;
}
