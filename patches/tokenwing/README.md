# Our changes to TokenWing

Base: see `BASE` (github.com/runmyai/tokenwing, branch `main`, commit `2397632`, release 0.2.0). The tree on the
server is `/ai/tokenwing`. Apply in order with `git apply`.

| Patch | What it does | Switch | Measured (4-bit Qwen3.8-Flash-Next, 8K context) |
|---|---|---|---|
| 0001 | The expert prediction's extra hyper-connection mix uses the merged card ops the layer's own mixes use | `MOE_STREAM_GUESS_HC_FUSED=1` | card time 29.0 -> 28.0 ms per token, about +1% |
| 0002 | Warps per row for one-column 8-bit matvecs on RX 6000 cards (the table had 1 for every type) | constant `GGML_HIP_RDNA2_NWARPS` in `mmvq.cu`, set to 2 | 1: 24.9, 2: 25.2, 4: 24.7 to 25.2, 8: 24.6 tok/s |
| 0003 | Three kernels that run a hyper-connection matvec together with the small steps around it | `GGML_CUDA_QWEN4_HC_FUSE=1`, off by default | about 400 fewer launches per token, but no speed gain; kept as a base for tuned kernels |
| 0004 | Cache warm-up: the predicted experts of the next layer that the processor will compute are read into its cache while the card works. Also two test switches (`MOE_STREAM_TEST_TOUCH`, the counters behind `MOE_STREAM_WARM`) | `MOE_STREAM_WARM=1` (idle worker threads read; needs the build without OpenMP), `MOE_STREAM_WARM_THREADS=N` (N extra reader threads, any build), off by default | 3-bit file: processor 6.0 -> 5.0 ms per token, speed unchanged (30.7 tok/s: the card sets the pace there). Made for files with big experts, where the processor sets the pace |

Builds: `build-hip` (ROCm only), `build-dl` (ROCm and CUDA as loadable modules, both cards), `build-dl-noomp` (the same
with `-DGGML_OPENMP=OFF`: the processor backend's own worker threads, a slightly faster expert step), `build-vulkan`.
Configure flags are in `docs/qwen3.8-flash-next-research.md`, section 1.7, and `bench/results.md`.
