# Our changes to TokenWing

Base: see `BASE` (github.com/runmyai/tokenwing, branch `main`, commit `2397632`, release 0.2.0). The tree on the
server is `/ai/tokenwing`. Apply in order with `git apply`. Each patch file is the whole difference of its source files against the base,
so a patch can carry more than one change (the table lists them).

| Patch | What it does | Switch | Measured (4-bit Qwen3.8-Flash-Next, 8K context) |
|---|---|---|---|
| 0001 | The expert prediction's extra hyper-connection mix uses the merged card ops the layer's own mixes use | `MOE_STREAM_GUESS_HC_FUSED=1` | card time 29.0 -> 28.0 ms per token, about +1% |
| 0002 | Warps per row for one-column 8-bit matvecs on RX 6000 cards (the table had 1 for every type) | constant `GGML_HIP_RDNA2_NWARPS` in `mmvq.cu`, set to 2 | 1: 24.9, 2: 25.2, 4: 24.7 to 25.2, 8: 24.6 tok/s |
| 0003 | Three kernels that run a hyper-connection matvec together with the small steps around it | `GGML_CUDA_QWEN4_HC_FUSE=1`, off by default | about 400 fewer launches per token, but no speed gain; kept as a base for tuned kernels |
| 0004 | Processor side (`ggml-cpu`, and the helper in `llama-moe-stream.cpp`). (a) Cache warm-up: the predicted experts of the next layer that the processor will compute are read into its cache while the card works. (b) A test switch that times the two expert steps and can read the weights first. (c) Down-weights prefetch during the gate + up step | (a) `MOE_STREAM_WARM=1` (idle worker threads read; needs the build without OpenMP), `MOE_STREAM_WARM_THREADS=N` (N extra reader threads, any build). (b) `MOE_STREAM_TEST_TOUCH=1` or `2`. (c) `MOE_STREAM_DOWN_PREFETCH=N`. All off by default | (a) 3-bit file: processor 6.0 -> 5.0 ms per token, speed unchanged (the card sets the pace there). Uncensored IQ4_XS file at 196K, chat test: 27.0 -> 27.5 tok/s. Made for files with big experts (UD-Q4_K_XL), where the processor sets the pace: not measured there yet. (c) no gain in any form (the step is limited by total memory traffic), keep off |
| 0005 | No expert prediction when every streamed layer holds all its experts in system memory (the prediction only decides what to read from the SSD ahead of time). `1` = the helper gets a copy of the layer's own picks, `2` = one-token step lists build no prediction at all. The overlap of card and processor stays. One line of it is in `qwen4exp.cpp` (file of patch 0001) | `MOE_STREAM_GUESS_CHEAP=1` or `2`, off by default; it switches itself off when not every expert is in memory | Uncensored IQ4_XS file, 8K: card time 29.1 -> 25.9 ms per token, 28.8 -> 30.2 tok/s (mode 2, 14 threads). At 196K it loses (26.6 against 27.0 on the chat test): there the processor is the slower side. **Not verified numerically yet** (the engine's text is not repeatable from run to run, so equal text cannot be the check; compare next-token probabilities) |

Builds: `build-hip` (ROCm only), `build-dl` (ROCm and CUDA as loadable modules, both cards), `build-dl-noomp` (the same
with `-DGGML_OPENMP=OFF`: the processor backend's own worker threads, a slightly faster expert step), `build-vulkan`.
Configure flags are in `docs/qwen3.8-flash-next-research.md`, section 1.7, and `bench/results.md`.
