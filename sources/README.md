# Engine sources

This folder holds the full source trees of both inference engines with all project changes already applied in git history (one commit per upstream/project change on top of the clean upstream snapshot). Build both engines on the server with [`scripts/build-engines.sh`](../scripts/build-engines.sh).

## `sources/llama.cpp`

- **Upstream:** `https://github.com/ggml-org/llama.cpp`
- **Base commit:** `8e23278c7` (2026-11-27)
- **License:** MIT (see `sources/llama.cpp/LICENSE`)

### Upstream pull requests included

1. **PR #29791** (Ruben Ortlam): Vulkan FP8 and scaled matmul support for quantized weights with a quant scale (Inkling's NVFP4 experts).
2. **PR #33186** (anujj): Small Inkling graph fix (`expand tau after embeddings`).
3. **PR #33116** (David Heinemeier Hansson, closed draft): Vulkan Inkling2 fusions (short conv, depth mix, loop controller, L2 clip, SITU).
4. **PR #32957** (Jeff Bolz): Vulkan `topk_moe` fusion with bias and weighted expert sum.

### Project changes included

| # | Summary | Switches / Notes |
|---|---|---|
| 1 | Vulkan short-conv fusion with in-place recurrent state (+ tests) | — |
| 2 | Wider workgroups (`1,024` vs `256`) for `depth_mix` and `loop_ctrl_down` | — |
| 3 | `vec4` loads shader for `depth_mix` (+ 3 tests) | `GGML_VK_INKLING2_NO_MIX4=1` disables |
| 4 | `vec4` loads shader for long-row `rms_norm` (+ 28 tests) | `GGML_VK_NO_RMS_NORM4=1` disables |
| 5 | RDNA2 NVFP4 `mul_mat_vec_id`: 2 rows per workgroup instead of 4 | `GGML_VK_FP4_ID_ROWS` overrides |
| 6 | Per-layer device placement override after split (e.g. `18-22:CUDA0`) | `LLAMA_LAYER_DEVICES` |
| 7 | Disable Turing tensor-core MMA kernels for GTX 16xx (`sm_75` dp4a fallback) | Build flags: `-DCMAKE_CUDA_FLAGS=-DGGML_CUDA_NO_TURING_MMA -DGGML_CUDA_FORCE_MMQ=ON` |
| 8 | Vulkan `mul_mat_id`: skip padded empty columns per warp/sub-block | — |
| 9 | RDNA2 prompt flash-attention tuning (head size 128) | `GGML_VK_FA_RDNA2_PROMPT=0` disables; test overrides `GGML_VK_FA_BR`, `_BC`, `_RS`, `_STAGE`, `_OCC_KB`, `_WG` |
| 10 | Exact-vector vocabulary distribution and direct sampling from logits (+ `tests/bench-sampler-vocab`) | `LLAMA_SAMPLER_DIRECT=0`, `LLAMA_SAMPLER_DIST_FAST=0` |
| 11 | Vulkan step scheduling ordered by dependency levels to reduce barriers | `GGML_VK_LEVEL_ORDER=0` disables |
| 12 | Router mode per-model engine presets (`engine`, `engine-env`, `engine-args`) | Used by `server/models.ini` for `ai-router` |

### Self-checks (`sources/llama.cpp`)

1. `test-backend-ops test -b Vulkan0 -o SHORT_CONV,DEPTH_MIX,LOOP_CTRL,L2_CLIP,SITU,TOPK_MOE,MUL_MAT_ID,RMS_NORM,RMS_NORM_MUL,FLASH_ATTN_EXT` must report no failures.
2. With `GGML_VK_PERF_LOGGER=1`, confirm fused step names appear in timings.
3. Run `bench/probe_tokens.py` + `bench/compare_probes.py` against a reference build (see `bench/results.md`).

---

## `sources/tokenwing`

- **Upstream:** `https://github.com/runmyai/tokenwing` (branch `main`, release `0.2.0`)
- **Base commit:** `2397632` (`239763282`, 2026-11-21)
- **License:** MIT (see `sources/tokenwing/LICENSE`)

### Project changes included

| # | Summary | Switches / Build flags |
|---|---|---|
| 1 | Fused hyper-connection ops in expert prediction (`guess`) path | `MOE_STREAM_GUESS_HC_FUSED=1` |
| 2 | RDNA2 warps per row (`GGML_HIP_RDNA2_NWARPS=2`, `GGML_HIP_RDNA2_NWARPS_K=1` in `mmvq.cu`) | Compile-time constants |
| 3 | Fused `qwen4exp` hyper-connection matvec + small steps | `GGML_CUDA_QWEN4_HC_FUSE=1` (off by default) |
| 4 | CPU predicted-expert cache warm-up, timing switch, and down-weights prefetch | `MOE_STREAM_WARM=1` (non-OpenMP build), `MOE_STREAM_WARM_THREADS=N`, `MOE_STREAM_TEST_TOUCH=1\|2`, `MOE_STREAM_DOWN_PREFETCH=N` |
| 5 | Skip SSD expert prediction when all streamed experts fit in system RAM | `MOE_STREAM_GUESS_CHEAP=1\|2` (off by default) |
| 6 | DeepSeek V4.1 Flash (`deepseek41`) model support (from mainline PRs #31086 / #31137 + streaming integration) | Automatic by model architecture |
| 7 | `IQ1_M` batched matrix kernel (`MMQ`) support | Automatic when batch > 8 tokens |
| 8 | Layer-by-layer prompt mode for `deepseek41` | `--moe-stream-layer-major 1` (paired with `--moe-stream-window 0` on this host) |
| 9 | `GGML_CUDA_NO_TURING_MMA` switch for GTX 16xx (`sm_75`) | `-DCMAKE_CUDA_FLAGS=-DGGML_CUDA_NO_TURING_MMA -DGGML_CUDA_FORCE_MMQ=ON` |
| 10 | Sparse tile flash-attention mode on RDNA2 / non-MMA cards | `GGML_CUDA_FA_TILE_SPARSE=0` disables, `=2` logs calls |
| 11 | Prompt-token recency ageing in VRAM follow pool ranking | `MOE_STREAM_VF_PROMPT_RECENCY=0` restores legacy counts |
| 12 | `deepseek41` reply shared expert computed inside GPU window | `DSV41_SHEXP_WINDOW=0` disables |
| 13 | `deepseek41` second hyper-connection mix weights moved into GPU window | `DSV41_HCMIX_WINDOW=0` disables |
| 14 | `test-backend-ops perf` matvec dense/cache-exceeding modes | `PERF_MATVEC=1\|3` |
| 15 | Node timing markers inside GPU pieces / replay lists | `GGML_TRACE_NODES=<prefix,...,op:NAME>` with `GGML_TRACE=<file>` |
| 16 | Second GPU (`CUDA0`) co-processor for hot reply experts | `--moe-stream-gpu-layers 0` + `MOE_COPROC=CUDA0`, `MOE_COPROC_N`, `MOE_COPROC_KEEP_MIB`, `MOE_COPROC_TIER=top` |
| 17 | Sparse vector flash-attention kernel + two-launch mask compaction | `GGML_CUDA_FA_VEC_SPARSE=0`, `GGML_CUDA_FA_COMPACT_CHUNKS=0`, `GGML_CUDA_FA_VEC_SPARSE=2` |
| 18 | `test-backend-ops` Qwen3.8 matvec perf mode & measured error print | `PERF_MATVEC=4`, `TEST_PRINT_ERR=1` |
| 19 | Persistent writing memory across prompts and restarts (`<model>.gguf.usage.json.wm`) | `MOE_STREAM_VF_WRITE_MEMORY=0` disables all; `MOE_STREAM_WM_FILL_WAIT=0`, `_FILL_SSD=0`, `_RELOAD=0`, `_FILE=0` |
