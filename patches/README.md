# llama.cpp patches

The patched llama.cpp used on the server is: one upstream commit, plus the patches in this folder, applied in order.

- Upstream: `https://github.com/ggml-org/llama.cpp`
- Base commit: see [BASE](BASE) (`8e23278c7`, 2026-11-27)

## Order

| # | File | What it is | Source |
|---|---|---|---|
| 1 | `upstream/0001-pr29791-vulkan-fp8-and-scaled-matmul.patch` | Lets the Vulkan backend run weights that carry a quant scale (Inkling's NVFP4 experts). Without it they fall back to the CPU. | llama.cpp pull request 29791 by Ruben Ortlam, open on 2026-11-28 |
| 2 | `upstream/0002-pr33186-inkling2-expand-tau-after-embeddings.patch` | Small Inkling graph fix. | llama.cpp pull request 33186 by anujj, merged upstream 2026-11-28 |
| 3 | `upstream/0003-pr33116-vulkan-inkling2-fusions.patch` | Merges Inkling's small steps on Vulkan: short conv, depth mix, loop controller, L2 clip, SITU. | llama.cpp pull request 33116 by David Heinemeier Hansson, closed draft; two commits, with two merge conflicts resolved by hand |
| 4 | `upstream/0004-pr32957-vulkan-topk-moe-with-bias.patch` | Merges Inkling's expert-selection chain into one step, and lets the sum of the 8 expert results run as one step. | llama.cpp pull request 32957 by Jeff Bolz, open on 2026-11-28; two merge conflicts resolved by hand |
| 5 | `0001-vulkan-fuse-short-conv-with-in-place-state.patch` | **Ours.** Lets the short-conv merge run when the model reads its recurrent state in place, and adds tests for that case. | this project |
| 6 | `0002-vulkan-wider-workgroups-for-depth-mix-and-loop-ctrl.patch` | **Ours.** Runs the depth-mix and first loop-controller kernels with 1,024 workers per group instead of 256, so each worker waits on memory fewer times. | this project |
| 7 | `0003-vulkan-vec4-loads-for-depth-mix.patch` | **Ours.** A second depth-mix shader that reads four numbers with one memory read. Per launch 10.1 → 4.5 µs; at 196K context 61.3 → 62.9 tok/s, same output. Adds three test cases. Off switch: `GGML_VK_INKLING2_NO_MIX4=1`. | this project |
| 8 | `0004-vulkan-vec4-loads-for-rms-norm.patch` | **Ours.** A second RMS-norm shader for long rows that reads four numbers with one memory read. Per launch 4.7 → 1.9 µs; at 196K context 62.9 → 64.3 tok/s. Adds 28 test cases. Off switch: `GGML_VK_NO_RMS_NORM4=1`. | this project |
| 9 | `0005-vulkan-nvfp4-mat-vec-id-rows-rdna2.patch` | **Ours.** The expert matrix step handles 2 rows per work group instead of 4 on this card generation. Per launch 52.8 → 49.8 µs for the larger of the two expert steps; at 196K context 64.4 → 64.8 tok/s, same output. Override: `GGML_VK_FP4_ID_ROWS`. | this project |
| 10 | `0006-llama-layer-devices-override.patch` | **Ours.** `LLAMA_LAYER_DEVICES`: place single layers on a chosen card after the split, for example `18-22:CUDA0`. With layers 18–22 on the NVIDIA card (no full-attention layer there) Inkling writes 15% faster when 100K tokens are loaded, at the same short-prompt speed. | this project |
| 11 | `0007-cuda-no-tensor-core-switch-for-gtx-16xx.patch` | **Ours.** Build switch `GGML_CUDA_NO_TURING_MMA`: the GTX 1660 has no tensor cores and ran the tensor-core kernels in a slow fallback. With the switch it uses the integer (dp4a) kernels. Reading at 196K: 580 → 750 tok/s on a short prompt, 518 → 732 on 14,700 tokens; output unchanged. The same change as TokenWing patch 9. **Needs the build flags below.** | this project |
| 12 | `0008-vulkan-mul-mat-id-skip-padded-columns.patch` | **Ours.** The batched expert step on cards without cooperative matrices computed the empty columns of each tile in full (an expert with 20 tokens fills 20 of 64 columns). They are now skipped per warp and per sub-block. Experts in a 14,700-token prompt: 6.67 → 5.91 s; output unchanged. | this project |
| 13 | `0009-vulkan-rdna2-prompt-attention-settings.patch` | **Ours.** Prompt attention on RDNA2 at head size 128: 16 rows per work group in 4 row groups, 64 columns per round, no occupancy limiter. The attention step is 1.9 to 2.1 times as fast (13.9 → 7.3 ms per call at 13,824 rows); a 103,000-token prompt reads at 495 instead of 326 tok/s. Off switch `GGML_VK_FA_RDNA2_PROMPT=0`; test switches `GGML_VK_FA_BR`, `_BC`, `_RS`, `_STAGE`, `_OCC_KB`, `_WG`. Rounding changes: as accurate as before against a full-precision run. | this project |
| 14 | `0010-sampling-exact-vector-dist-and-direct-from-logits.patch` | **Ours.** Picking a token from the probabilities of the whole vocabulary (Inkling's own sampling defaults, what OpenCode gets): exp() with vectors that return the bits of the C library's expf (checked for all 2.2 billion floats in the range), the sum still in token order, and no 2.4 MB candidate list when the chain only picks. Same picks, same probabilities, same seeded text. Written tokens with default sampling 55.0 → 63.6 tok/s at 9,000 tokens loaded; a real OpenCode task 59.0 → 63.5. Test tool `tests/bench-sampler-vocab`. Off switches: `LLAMA_SAMPLER_DIRECT=0`, `LLAMA_SAMPLER_DIST_FAST=0`. | this project |
| 15 | `0011-vulkan-step-order-by-dependency-levels.patch` | **Ours.** The steps of a token's graph in order of their dependency levels, so the card needs fewer "finish everything first" barriers: 1,486 → 1,061 per written token for the same 2,010 steps (the minimum is 977). The merged steps are taken from a recorded run of the same graph, so they stay as the engine made them. A written token 15.79 → 15.53 ms (63.3 → 64.4 tok/s), same seeded output. Off switch: `GGML_VK_LEVEL_ORDER=0`. | this project |
| 16 | `0012-server-router-engine-per-model.patch` | **Ours.** Router mode: a menu entry may name the program that starts its model (`engine`), extra environment for it (`engine-env`) and extra arguments passed on unchecked (`engine-args`), so the daily router can start our patched build and TokenWing. Router only; model inference is unchanged. Built in its own tree, `/ai/llama.cpp-router` (branch `router-engines`), for the service `ai-router` (GUIDE 4.3 and 6.0e). | this project |

The files under `upstream/` are other people's work from llama.cpp, which is MIT licensed. They are kept here so the
tree can be rebuilt even if those pull requests change. When upstream merges one of them, drop it and move `BASE`
forward.

## Rebuilding the tree

Since 2 Dec 2026 the result is also in the repository: `sources/llama.cpp` is the upstream snapshot followed by one commit
per patch file, in the order above, and its tree is identical to `/ai/llama.cpp-fusion` (`test-loads5`, tree
`02205c4a…`); `sources/tokenwing` is the same for TokenWing (`patches/tokenwing`, identical to `/ai/tokenwing`,
`deepseek41`, tree `a8c4f295…`). Build from there, or recreate the tree from the patch files:

```bash
scripts/make-llama-tree.sh /ai/llama.cpp-new
```

Then build on the server, in that folder, the same way as the other trees (see GUIDE.md, sections 3.3 and 6.3).

Since 2026-11-29 the build that runs is `/ai/llama.cpp-fusion/build-cuda-vulkan-nomma` (branch `test-loads5`): the
same options as `build-cuda-vulkan`, plus `-DCMAKE_CUDA_FLAGS=-DGGML_CUDA_NO_TURING_MMA -DGGML_CUDA_FORCE_MMQ=ON`
(patch 11 does nothing without them). `build_nomma.sh` in that tree configures and builds it from the other
build's options. `build-cuda-vulkan` is kept as the state before patches 11 to 13.

## Checking a change

1. `test-backend-ops test -b Vulkan0 -o SHORT_CONV,DEPTH_MIX,LOOP_CTRL,L2_CLIP,SITU,TOPK_MOE,MUL_MAT_ID,RMS_NORM,RMS_NORM_MUL,FLASH_ATTN_EXT` must report no failures.
2. With `GGML_VK_PERF_LOGGER=1`, the merged step's name must appear in the timings. A passing test does not prove the
   merge is used in the real model.
3. `bench/probe_tokens.py` on the old and the new build, then `bench/compare_probes.py`. A new merge should differ from
   the unmerged build by no more than Vulkan and ROCm differ from each other (see `bench/results.md`).
