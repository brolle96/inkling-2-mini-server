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

The files under `upstream/` are other people's work from llama.cpp, which is MIT licensed. They are kept here so the
tree can be rebuilt even if those pull requests change. When upstream merges one of them, drop it and move `BASE`
forward.

## Rebuilding the tree

```bash
scripts/make-llama-tree.sh /ai/llama.cpp-new
```

Then build on the server, in that folder, the same way as the other trees (see GUIDE.md, sections 3.3 and 6.3).

## Checking a change

1. `test-backend-ops test -b Vulkan0 -o SHORT_CONV,DEPTH_MIX,LOOP_CTRL,L2_CLIP,SITU,TOPK_MOE,MUL_MAT_ID,RMS_NORM,RMS_NORM_MUL` must report no failures.
2. With `GGML_VK_PERF_LOGGER=1`, the merged step's name must appear in the timings. A passing test does not prove the
   merge is used in the real model.
3. `bench/probe_tokens.py` on the old and the new build, then `bench/compare_probes.py`. A new merge should differ from
   the unmerged build by no more than Vulkan and ROCm differ from each other (see `bench/results.md`).
