# Speed test results

All runs use `bench/bench.py`: the same fixed prompt, 256 tokens written, temperature 0.
"Read" is how fast the model takes in the prompt, "write" is how fast it produces text. Both in tokens per second.
Model file in every run: `Inkling-2-Mini-UD-Q4_K_M.gguf`. KV cache `q8_0`, 6 threads.

## 2026-11-28

| Setup | Context | Prompt chunk (`-ub`) | Prompt size | Read | Write | NVIDIA used (of 5758 MiB) | AMD used (of 16368 MiB) |
|---|---|---|---|---|---|---|---|
| **Baseline**: normal build, AMD card only (experts on the processor) | 262144 | 512 | 2,330 | 65.5 | 14.1 | 0 | about 10,200 |
| Fixed build, both cards | 32768 | 512 | 2,330 | 534 | 42.4 | 4,017 | 12,861 |
| Fixed build, both cards | 131072 | 512 | 2,330 | 534 | 41.2 | 4,893 | 14,578 |
| Fixed build, both cards | 196608 | 512 | 2,330 | 530 | 41.3 | 5,479 | 15,722 |
| Fixed build, both cards | 196608 | 256 | 2,330 | 424 | 41.0 | 5,139 | 15,311 |
| Fixed build, both cards | 262144 | 512 | – | does not start (NVIDIA card out of memory) | | | |
| Fixed build, both cards | 262144 | 256 | 2,330 | 407 | 40.4 | 5,627 | 16,349 (full) |
| Fixed build, both cards | 262144 | 128 | 2,330 | 364 | 41.1 | 5,415 | 16,121 |
| Fixed build, both cards, **long prompt** | 196608 | 512 | 103,065 | 297 | 29.4 | 5,479 | 15,712 |

Notes:

- "Fixed build" = llama.cpp `8e23278c7` + pull request 29791 (Vulkan scaled matmul), in `/ai/llama.cpp-vkfix` on the server.
- "Both cards" = `--device CUDA0,Vulkan1 -ts 6,43`: the NVIDIA card holds layers 0–5, the AMD card holds the rest.
- The written text was identical (same checksum `d0670fbcb6`) in every run, including the baseline.
- Self-check `test-backend-ops test -b Vulkan1 -o MUL_MAT_ID`: 1292 OK, 0 failed, 8 not supported.
- Memory grows with context by about 17.5 MiB per 1,000 tokens on the AMD card and about 8.9 MiB per 1,000 tokens on the NVIDIA card at `-ub 512`.

## 2026-11-28, how many layers the NVIDIA card holds (fixed build, short prompt)

Fewer layers on the slower NVIDIA card is faster, but leaves less room on the AMD card for context.

| Layers on NVIDIA (`-ts`) | Context tested | Read | Write | NVIDIA used | AMD used |
|---|---|---|---|---|---|
| 6 (`6,43`) | 32768 | 534 | 42.4 | 4,017 | 12,861 |
| 4 (`4,45`) | 32768 | 597 | 46.7 | 2,563 | 14,013 |
| 4 (`4,45`) | 131072 | 598 | 47.2 | 2,575 | 16,009 |
| 2 (`2,47`) | 32768 | 685 | 48.7 | 1,407 | 15,171 |
| 1 (`1,48`) | 32768 | 722 | 49.3 | 823 | 15,749 |
| 0 (AMD alone, Vulkan) | 8192 | 798 | 50.0 | 62 | 15,850 |
| 0 (AMD alone, **ROCm** build `build-hip`) | 8192 | 1071 | 43.6 | 55 | 16,230 |

Note: with a different split the written text can differ slightly from the 6-layer runs (different hardware does part of the maths), while still being correct code.

## 2026-11-28, draft model (`dspark-Inkling-2-Mini-Q8_0.gguf`), 6 layers on NVIDIA, 131072 context

Draft flags: `-md /ai/models/dspark-Inkling-2-Mini-Q8_0.gguf --spec-type draft-dspark -ngld 99 -ctkd q8_0 -ctvd q8_0 --spec-draft-n-ubatch 64`.
Without the last three flags the draft model needs about 2 GB of card memory and can overflow the AMD card; with them about 0.9 GB.

Repetitive code prompt, fully predictable sampling (`bench.py`), no draft = read 534 / write 41.2:

| Look-ahead (`--spec-draft-n-max`) | Read | Write |
|---|---|---|
| 2 | 481 | 49.3 |
| 3 | 481 | 57.9 |
| 5 | 482 | 61.7 |
| 7 | 483 | 70.7 |

Realistic chat requests (`bench_chat.py`), writing speed per kind of task:

| Randomness (temperature) | Setup | New code | Rewrite code | Explanation | Overall |
|---|---|---|---|---|---|
| 1.0 | no draft | 37.0 | 36.8 | 37.4 | 37.1 |
| 1.0 | draft, 3 ahead | 32.1 | 41.8 | 29.6 | 33.8 |
| 1.0 | draft, 5 ahead | 37.0 | 39.5 | 24.9 | 32.5 |
| 1.0 | draft, 7 ahead | 32.1 | 39.4 | 23.5 | 30.3 |
| 1.0 | draft, 5 ahead, sampled guesses | 26.6 | 33.3 | 21.9 | 26.5 |
| 1.0 | draft, 7 ahead, sampled guesses | 24.8 | 33.4 | 19.9 | 24.9 |
| 0.2 | no draft | 36.5 | 38.2 | 36.6 | 37.1 |
| 0.2 | draft, 2 ahead | 38.1 | 44.9 | 32.2 | 37.7 |
| 0.2 | draft, 3 ahead | 39.7 | 50.1 | 31.1 | 38.8 |
| 0.2 | draft, 5 ahead | 40.2 | 43.8 | 26.2 | 34.9 |

## 2026-11-28, ROCm and NVIDIA together (dynamic-backend build `/ai/llama.cpp-vkfix/build-dl`)

Built with `-DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=ON` plus CUDA, HIP and Vulkan.
One program sees `CUDA0`, `ROCm0`, `Vulkan0`, `Vulkan1`. Short prompt, 32768 context unless noted.

| Devices | Layers on NVIDIA | Read | Write | NVIDIA used | AMD used |
|---|---|---|---|---|---|
| `CUDA0,Vulkan1` (reference, same build) | 6 | 533 | 40.9 | 4,017 | 12,862 |
| `CUDA0,ROCm0` | 6 | 631 | 40.8 | 4,013 | 13,289 |
| `CUDA0,ROCm0` | 4 | 727 | 41.4 | 2,571 | 14,496 |
| `CUDA0,ROCm0` | 2 | 864 | 42.5 | 1,415 | 15,652 |
| `CUDA0,ROCm0`, 131072 context | 6 | 628 | 40.7 | 4,889 | 15,389 |

ROCm reads 18–26% faster than Vulkan on the AMD card; Vulkan writes up to 15% faster; ROCm needs 0.4–0.8 GB more AMD memory.

## 2026-11-28, where the time goes (AMD card alone, Vulkan, `GGML_VK_PERF_LOGGER=1`)

Each token is one graph split on `Vulkan1` (plus a tiny CPU split for the embedding lookup); no CPU fallbacks.

**Writing one token (21.2 ms with the logger on, 100-token window):**

| Group | ms per token | Share |
|---|---|---|
| Expert matmuls, NVFP4 (`MUL_MAT_ID_VEC`, 88 launches) | 3.77 | 17.8% |
| Expert matmuls, Q8_0 / Q5_K layers 20–23 | 0.43 | 2.0% |
| Attention weight matmuls, Q8_0 (q, k, v, out, gate, rel) | 3.07 | 14.5% |
| Output head, Q8_0 201024x2304 | 0.87 | 4.1% |
| Flash attention (short context) | 0.58 | 2.7% |
| **All small ops** (SCALE 626x, MUL 556x, ADD 456x, CONCAT 413x, CONT 384x, TANH 289x, norms, tiny f32 matmuls, conv, …; roughly 5,000 launches at ~2 µs each) | **12.5** | **59%** |

**Reading a 508-token batch (606 ms):** NVFP4 expert matmuls 40.4%, flash attention 12.4%, Q8_0 attention matmuls 10.5%, Q5_K/Q8_0 experts 3.7%, small ops about 32%.

Reading of this: decode is dominated by per-launch overhead of tiny ops (fusion target); prompt reading is dominated by the NVFP4 expert matmul (kernel target: no integer-dot NVFP4 shader exists on Vulkan).

## 2026-11-28, Vulkan fusion patch (test copy `/ai/llama.cpp-fusion`)

Tree: `8e23278c7` + PR 29791 + upstream #33186 (tau expand) + commits `935b36b99` and `750346131` from closed draft PR 33116 (two conflicts resolved by hand: keep the new push-constant structs; keep the existing test tolerance).
Self-check on `Vulkan1`: DEPTH_MIX 22/22, LOOP_CTRL 4/4, SHORT_CONV 70/70, L2_CLIP 16/16, SITU 4/4, MUL_MAT_ID 1290 OK (8 not supported), 0 failures.

| Setup | Before: read / write | With fusion: read / write |
|---|---|---|
| AMD alone, 8192 | 813 / 50.2 | 925 / 56.0 |
| 2 layers on NVIDIA, 32768 | 685 / 48.7 | 769 / 54.3 |
| 4 layers on NVIDIA, 131072 | 598 / 47.2 | 662 / 50.4 |
| 6 layers on NVIDIA, 196608 | 530 / 41.3 | 581 / 42.7 |

Written text identical before and after (checksum `d0670fbcb6`, AMD alone).

Profile after fusion (AMD alone, writing): 18.0 ms per token with the logger on, about 3,600 launches per token; big matmuls 8.7 ms (48%), everything else 9.3 ms (52%).
Fusions seen firing: DEPTH_MIX, LOOP_CTRL, L2_CLIP, SITU. **Not firing: SHORT_CONV** (192 plain `SSM_CONV` launches per token remain).
Largest remaining small-step groups per token: fused DEPTH_MIX 1.35 ms (91 launches at ~15 µs), ADD 360x, fused LOOP_CTRL 0.70 ms, RMS_NORM_MUL 152x, SCALE 293x, CONT 264x, CONCAT 197x, SSM_CONV 192x, CPY 193x, MUL 170x.

## 2026-11-28, our first own patch: short-conv fusion with the state read in place

Patch file: `patches/0001-vulkan-fuse-short-conv-with-in-place-state.patch` (applies on top of `/ai/llama.cpp-fusion`; uncommitted there).

Why: upstream #30139 (2026-11-27) reads the recurrent state in place, so the conv's `past` input and the state cell it stores to are the same memory. The fusion from PR 33116 refuses any overlap, so SHORT_CONV never fused in the real model, and its tests never covered that case. The shader reads a channel's past values before storing them, so it is safe when one invocation covers a whole sequence. The patch allows the exact-alias case for Ts <= 64 (forces `run = Ts`), keeps the unfused path for larger batches, and adds 51 in-place test cases.

Self-check on `Vulkan1`: SHORT_CONV 121/121 (51 new in-place cases), DEPTH_MIX 22/22, LOOP_CTRL 4/4, L2_CLIP 16/16, SITU 4/4.

| Setup | No fusion: read / write | PR 33116 fusion | + our patch |
|---|---|---|---|
| AMD alone, 8192 | 813 / 50.2 | 925 / 56.0 | 943 / 62.1 |
| 2 layers on NVIDIA, 32768 | 685 / 48.7 | 769 / 54.3 | 766 / 59.8 |
| 4 layers on NVIDIA, 131072 | 598 / 47.2 | 662 / 50.4 | 659 / 57.0 |
| 6 layers on NVIDIA, 196608 | 530 / 41.3 | 581 / 42.7 | 578 / 45.9 |

Profile after the patch (AMD alone, writing): 15.8 ms per token with the logger on, about 2,600 launches; big matmuls 8.7 ms (55%), everything else 7.1 ms (45%). All five fusions fire (SHORT_CONV 192 launches per token).
Largest remaining small-step groups per token: fused DEPTH_MIX 1.65 ms (120 launches), fused LOOP_CTRL 0.70 ms, RMS_NORM_MUL 0.69 ms (152x), fused SHORT_CONV 0.43 ms, CONT 0.40 ms (200x), SCALE 101x, SIGMOID 96x, SET_ROWS 96x, MUL 106x.

Output check (`bench/probe_tokens.py` + `bench/compare_probes.py`, 256 tokens, temperature 0, top-candidate probabilities):

| Comparison | Identical tokens | Median shift | 95th percentile | Max |
|---|---|---|---|---|
| Vulkan no fusion vs ROCm (two accepted paths) | 92, then ' best' 0.369 vs ' m' 0.362 flips | 0.00021 | 0.032 | 0.093 |
| Vulkan no fusion vs our patch | 92, same flip | 0.00044 | 0.035 | 0.078 |
| Our patch vs ROCm | all 256 | 0.00006 | 0.021 | 0.114 |
| Same build twice (static vs dynamic) | all 256 | 0 | 0 | 0 |

So the patched build is not character-identical to the unfused Vulkan build, but it differs by no more than two accepted backends differ from each other.

## 2026-11-28, our second patch: wider work groups for the depth-mix and loop-controller kernels

Patch file: `patches/0002-vulkan-wider-workgroups-for-depth-mix-and-loop-ctrl.patch` (`BLOCK_SIZE` 256 → 1024, `MAX_SG` 64 → 256 in `inkling2_depth_mix.comp` and `inkling2_loop_ctrl_down.comp`).

Why: the fused depth mix ran as one work group of 256 invocations; with n = 2304 each invocation loops 9 times, and each loop waits on memory. 1,024 invocations (the card's maximum) cut that to 3 loops.

| Setup | Patch 1: read / write | + patch 2 |
|---|---|---|
| AMD alone, 8192 | 943 / 62.1 | 925 / 64.8 |
| 2 layers on NVIDIA, 32768 | 766 / 59.8 | 755 / 61.7 |
| 4 layers on NVIDIA, 131072 | 659 / 57.0 | 658 / 57.6 |
| 6 layers on NVIDIA, 196608 | 578 / 45.9 | 574 / 46.0 |

Per launch: fused DEPTH_MIX 14.8 → 10.2 µs (and 10.9 → 8.9 µs for its second variant); fused LOOP_CTRL 7.3 → 6.9 µs.
Profile (AMD alone, writing): 15.4 ms per token with the logger on, 2,592 launches; small steps 6.7 ms (43%).
Self-check: DEPTH_MIX 22/22, LOOP_CTRL 4/4, SHORT_CONV 121/121, L2_CLIP 16/16, SITU 4/4. Output checksum unchanged from patch 1 (`35ee86278c`).
The patch series was re-verified: base commit + 5 patch files gives a tree identical to `/ai/llama.cpp-fusion`.

## 2026-11-28, expert-selection merge (upstream PR 32957)

Patch file: `patches/upstream/0004-pr32957-vulkan-topk-moe-with-bias.patch` (one commit by Jeff Bolz; two conflicts with the PR 33116 code in `ggml_vk_graph_optimize` resolved by keeping both sides).

Effect on the graph: the nine-step expert-selection chain becomes one `TOPK_MOE_SIGMOID_NORM_BIAS` launch per layer step, and the sum of the 8 expert outputs becomes one `MULTI_ADD`. Launches per token 2,592 → 2,256.

| Setup | Before: read / write | With the merge |
|---|---|---|
| AMD alone, 8192 | 925 / 64.8 | 920 / 67.5 |
| 2 layers on NVIDIA, 32768 | 755 / 61.7 | 755 / 64.0 |
| 4 layers on NVIDIA, 131072 | 658 / 57.6 | 659 / 61.5 |
| 6 layers on NVIDIA, 196608 | 574 / 46.0 | 576 / 48.1 |

Self-check on `Vulkan1`: TOPK_MOE 694/694, ARGSORT 101/101, TOP_K 534/534, DEPTH_MIX 22/22, LOOP_CTRL 4/4, SHORT_CONV 121/121, L2_CLIP 16/16, SITU 4/4.
Output checksum `d0670fbcb6`: identical to the unfused Vulkan build again.
Profile (AMD alone, writing): 14.6 ms per token with the logger on; small steps 5.9 ms (41%).
Patch series re-verified: base commit + 6 patch files gives a tree identical to `/ai/llama.cpp-fusion`.

## 2026-11-28, long-context profile with the current best build

Setup: `/ai/llama.cpp-fusion` (all six patches), `--device CUDA0,Vulkan1 -ts 6,43`, context 196608, prompt of 103,065 tokens, 200 tokens written.

| | Value |
|---|---|
| Read (average over the whole prompt) | 303 tok/s |
| Write with 103K tokens in context | 30.2 tok/s (33.2 ms per token) |
| Memory | NVIDIA 5,447 of 5,758 MiB, AMD 15,713 of 16,368 MiB |

Where a written token's time goes at 103K (AMD part from `GGML_VK_PERF_LOGGER`, NVIDIA part by subtraction):

| Part | ms per token |
|---|---|
| AMD: attention over the context (6–7 full-attention steps at ~456 µs, 35 sliding-window steps at ~22 µs) | 4.0 |
| AMD: expert matmuls | 4.5 |
| AMD: attention-weight matmuls and output head | 4.2 |
| AMD: small steps | 8.0 |
| NVIDIA: its 6 layer steps (about 8 ms at short context) | about 13 |

- The AMD full-attention kernel moves ~225 MB of 8-bit cache per step in 456 µs: ~490 GB/s, about 86% of the card's 576 GB/s.
- The NVIDIA card costs ~1.3 ms per layer step against ~0.31 ms on the AMD card; its full-attention layer 5 adds ~5–6 ms per token at 103K.
- Late in the prompt, reading is 71% attention, 14% experts, 16% everything else.

## 2026-11-28, NVIDIA card: first checks (6 layers on NVIDIA, 32768 context, current best build)

| Check | Read | Write |
|---|---|---|
| Normal | 576 | 47.6 |
| `GGML_CUDA_DISABLE_GRAPHS=1` (recorded launch sequences off) | 573 | 47.5 |
| `GGML_CUDA_DISABLE_FUSION=1` (merged steps off on the NVIDIA side) | 561 | 46.1 |

While writing, the GTX 1660 SUPER shows 18–19% utilisation, 1530 of 2100 MHz, about 42 W of 125 W, state P2, PCIe gen 3 x4.
So CUDA graphs make no difference here, the CUDA fusions are worth about 3%, and the card is idle about 80% of the time
and not at full clock. Not done yet: the long-context test with the full-attention layer kept off the NVIDIA card
(`-ts 5,44` at 131072 with a 100K prompt), and per-operation timing on the CUDA side.
Qwen3.8-Flash-Next UD-IQ3_XXS: download complete, all 4 parts match the publisher's SHA-256 checksums; not tested yet.

## 2026-11-28 15:12, device names changed

The server was powered off and started again. Afterwards the two Vulkan devices had swapped numbers (the AMD card was `Vulkan0`, the NVIDIA card `Vulkan1`) and `/sys/class/drm/card0`/`card1` had swapped too. Every result above this point uses the old name `Vulkan1` for the AMD card.

From here on `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.x86_64.json` is set by `run-server` and by `bench/start-test.sh`, so the AMD card is always `Vulkan0` and the NVIDIA card is only `CUDA0`.

Check of the main server's config after the fix (main build `/ai/llama.cpp`, the `Qwen-35b` preset's settings, `--device Vulkan0,CUDA0`, context 196608): loads 15,270 MiB on the AMD card and 4,584 MiB on the NVIDIA card; read 637, write 58.5.

## 2026-11-28 evening, NVIDIA side: layer placement, split check, clocks

All on `/ai/llama.cpp-fusion` (all six patches), `--device CUDA0,Vulkan0`.

### Full-attention layer 5 off the NVIDIA card (first measurement, clocks not yet held steady)

Context 131072, prompt of 103,065 tokens, 200 tokens written.

| Layout | Read | Write | NVIDIA memory | AMD memory after the run |
|---|---|---|---|---|
| `-ts 6,43` (layer 5 on NVIDIA) | 335.1 | 35.8 | 4,822 MiB | not recorded |
| `-ts 5,44` (layer 5 on AMD) | 366.8 | 48.7 | 3,084 MiB | 15,825 of 16,368 MiB |

Short prompt with `-ts 5,44` at 131K: 613.5 / 53.0. Caution: these two long runs were made before the AMD clock
problem below was found, so part of the difference can be chance. Re-measured further down.

### Split check (does work bounce to the processor?)

`GGML_SCHED_DEBUG=1` with `-v`, `-ts 5,44`: every token's work is cut into exactly 3 pieces: CPU (0 inputs, the
token lookup), CUDA0 (7 inputs), Vulkan0 (15 inputs). No detours inside the NVIDIA card's layers.

### Write speed flipped at random: the AMD card's clock

Same server, same prompt, same settings (`-ts 5,44`, 131072, NVIDIA clock locked at 1785 MHz), 12 runs in a row,
sampled while writing:

| Runs | Write | Processor core of main thread | AMD core clock | AMD power |
|---|---|---|---|---|
| 1, 2, 6, 8, 10 | 47.8–49.8 | 3.3–3.5 GHz | 1,363–1,446 MHz | 120–124 W |
| 3, 4, 9, 12 | 54.9–56.8 | 4.5–4.9 GHz | 1,713–1,797 MHz | 136–161 W |
| 5, 7, 11 | 60.7–61.0 | 5.1 GHz | 2,147–2,195 MHz | 213–216 W |

What it is not:

- Not the kind of processor core: pinned to the fast cores (0–11) it still flips (60.5 / 51.9 / 60.5 / 50.7 / 55.9 / 47.7).
- Not processor frequency: with the governor on `performance` (5.3 GHz fixed) it still flips (49.3–60.6), following
  the AMD clock only. The processor frequency was following the AMD card, not causing it.
- Not memory pressure: at 32768 context with 2.8 GB free on the AMD card it flips too (57.4–60.7, then 49.6, 50.1).
- `power_dpm_force_performance_level = high` does not hold the clock (48.1–60.1 with it set).

One 2,400-token generation with `high` set: 1,350–1,600 MHz and 50–55 tok/s for the first 12 s, then a jump to
~2,150 MHz and 61 tok/s, then a slow decline to ~1,900–2,000 MHz.

What holds it: `power_dpm_force_performance_level = manual` and the top step written to `pp_dpm_sclk`
(`echo 2`), with the card kept awake (`power/control = on`). 14 runs in a row: 61.4–62.0 tok/s, AMD clock reading
2,097–2,236 MHz, 228–231 W. The `COMPUTE` power profile on top changes nothing (61.7 with the default profile).

### NVIDIA clock, with the AMD card held steady (6 runs each, `-ts 5,44`, 32768)

| NVIDIA clock | Write (avg, min–max) |
|---|---|
| free (drops to 1,530 MHz while writing) | 60.8 (60.5–61.1) |
| locked 1650 | 60.9 (60.7–61.1) |
| locked 1785 | 61.4 (61.2–61.8) |
| locked 1920 | 62.3 (62.0–62.4) |
| `-lgc 2100,2100` (the card delivers ~1,890–1,920) | 62.2 (61.9–62.4) |
| range 1785–2100 | 61.8 (61.5–62.0) |

The lock is worth about 2.5%. An earlier reading of "+16% from the clock lock" was the AMD card's mode, not the lock.

### Processor governor, with both cards held steady

`powersave` + `balance_performance`: 62.0 (61.8–62.1). `performance`: 61.9 (61.8–62.4). No difference.

### Consequence for everything above this section

Every result above was measured with the AMD card on `auto`, so each one may come from the slow, the middle or the
fast mode. Comparisons of a few percent between builds or layouts are not reliable; the big steps (14 → 41 → 67)
are. From here on `server/perf-mode.sh on` (installed as `/ai/models/perf-mode`) is switched on before measuring.

## 2026-11-28 evening, steady-clock re-measurement (`perf-mode on`)

Build `/ai/llama.cpp-fusion`, `bench/bench.py --runs 3` (2,330-token prompt, 256 tokens written). AMD card on manual
top clock step and kept awake, NVIDIA `-lgc 2100,2100`, processor governor `performance`. Runs agree within 0.3 tok/s.

| Setup | Read | Write (3 runs) | NVIDIA / AMD memory after load, MiB |
|---|---|---|---|
| AMD alone (`--device Vulkan0 -ts 1`), 8K | 939.1 | 69.5 (69.5, 69.4, 69.6) | 4 / 15,844 (+521 overflow) |
| `-ts 2,47`, 32K | 777.0 | 65.8 (65.6, 65.8, 65.8) | 1,350 / 15,166 |
| `-ts 4,45`, 131K | 669.6 | 63.1 (63.1, 63.1, 63.2) | 2,506 / 15,928 |
| `-ts 5,44`, 131K | 626.4 | 62.0 (62.0, 62.1, 62.0) | 3,084 / 15,349 |
| `-ts 6,43`, 131K | 585.3 | 60.4 (60.4, 60.3, 60.4) | 4,822 / 14,498 |
| `-ts 6,43`, 196K | 584.2 | 60.4 (60.6, 60.3, 60.4) | 5,408 / 15,642 |

Prompt of 103,065 tokens (`--runs 1 --gen 200 --funcs 1700`), context 131072:

| Layout | Read | Write | Memory after the run, MiB |
|---|---|---|---|
| `-ts 5,44` | 374.6 | 50.5 | NVIDIA 3,100 / AMD 15,825 (+135 overflow) |
| `-ts 6,43` | 336.3 | 43.7 | NVIDIA 4,836 / AMD 14,972 (+130 overflow) |

Cost of the NVIDIA card at short context: 69.5 → 65.8 → 63.1 → 62.0 → 60.4 tok/s for 0, 2, 4, 5, 6 layers, that is
14.39 → 15.20 → 15.85 → 16.13 → 16.56 ms per token, about 0.36 ms per layer moved from the AMD card to the NVIDIA card.

Layer sizes in the model file (`bench/tensor_sizes.py`): layers 0–19 take 575–585 MiB each (547 MiB of it NVFP4
experts), layers 20–23 take 818 MiB each, `output.weight` 469 MiB (Q8_0, 2304 x 201,024), `token_embd.weight` 469 MiB.

Boot service `ai-perf-mode.service`: installed and enabled; started by hand it exits with status 0 under SELinux
enforcing, no denials logged. Not yet tested through a real restart.

## 2026-11-28 evening, goal "196K context and 60 tokens per second"

The owner set this goal after the steady-clock numbers. State when it was set: `-ts 6,43` at 196608 context writes at
60.4 tok/s (60.6, 60.3, 60.4) and reads at 584 on the standard test, so the goal is touched with almost no margin.
Work below is about a safe margin.

### Five layers on the NVIDIA card at 196K (`-ts 5,44`)

| Batch (`-ub`) | Read | Write | NVIDIA / AMD after load, MiB | Note |
|---|---|---|---|---|
| 512 | 133.2 | 49.5 | 3,086 / 15,888 + 756 overflow | does not fit, spills into system RAM |
| 256 | 466.8 | 62.4 | 3,036 / 16,240 | fits with 128 MiB to spare: not safe |
| 128 | 408.6 | 62.2 | 3,014 / 16,054 | fits with 314 MiB to spare |

### Where the memory goes at 196K (start-up log with `-v`)

| | `-ts 6,43`, `-ub 512` | `-ts 5,44`, `-ub 256` |
|---|---|---|
| NVIDIA: model | 3,452.66 | 2,876.95 |
| NVIDIA: context memory (KV) | 408.00 + 19 | 13.28 |
| NVIDIA: working space (compute buffer) | 1,432.57 | 48.65 |
| AMD: model | 11,907.67 | 12,483.38 |
| AMD: context memory (KV) | 2,856.00 + 108 | 3,264.00 + 93 |
| AMD: working space (compute buffer) | 738.06 | 370.17 |

The full-attention context memory is 408 MiB per slot at 196K (8 slots, q8_0). The working space is dominated by the
attention mask, which is batch x context in size (and kept twice, once as 32-bit and once as 16-bit numbers): this
is why a full-attention layer on the NVIDIA card costs it 1.4 GB of working space, and why halving the batch frees
memory. Memory in use also grows by roughly 470 MiB while a 100K-token prompt is processed (15,349 → 15,825 MiB in the
`-ts 5,44` 131K run), so "after load" numbers are not the peak.

### Where a written token's time goes at 196K (`-ts 6,43`, `GGML_VK_PERF_LOGGER=1`, 100 tokens)

The whole token takes 16.56 ms (60.4 tok/s): about 12.6 ms for the AMD card's 42 layer steps plus the output layer,
about 3.96 ms for the NVIDIA card's 6 layer steps (0.66 ms per step against 0.30 on the AMD card).

AMD part, per token (the logger itself slows the run to 57.4 tok/s; sum 13.0 ms, about 1,995 launches):

| Group | ms per token | Launches |
|---|---|---|
| Expert matmuls (NVFP4 3.22, q5_K 0.23, q8_0 0.19) | 3.65 | 84 |
| Attention and projection matmuls, q8_0 (3072x2304 1.34, 2304x3072 0.66, 1024 0.50, 384 0.12) | 2.63 | 252 |
| Output layer (201,024 x 2304, q8_0) | 0.87 | 1 |
| Flash attention (sliding window 512 / 768) | 0.52 | 42 |
| Depth mix (two fused forms: 10.4 µs x 80 and 8.9 µs x 29) | 1.09 | 109 |
| Loop controller (7.0 µs x 96) | 0.67 | 96 |
| RMS norm with weight (4.7 µs x 139) | 0.65 | 139 |
| Copies (`CONT`, 2.1 µs x 193) | 0.40 | 193 |
| Short convolution (2.2 µs x 168) | 0.38 | 168 |
| Small matmuls (f32 / bf16) | 0.90 | 336 |
| Everything else (clip, mul, set rows, pad, sigmoid, sub, ...) | 1.27 | ~575 |

The big matmuls already run near the card's memory speed (for example the output layer reads 463 MB in 874 µs,
about 530 GB/s of 576). The time of a small launch grows with the number of memory reads one worker issues one after
another: a plain multiply takes 1.8 µs, the weight norm with 9 loop rounds 4.7 µs, the depth mix with about 60 reads
10.4 µs. Plan: rewrite the slow small steps so every worker handles four numbers at once and reads each input once.

The NVIDIA side cuts each token into 3 pieces only, uses recorded launches (`USE_GRAPHS = 1`), and reports no fallback.

## 2026-11-28 evening, faster depth-mix shader (our patch 3)

Tree `/ai/llama.cpp-fusion`, branch `test-loads4`, commit `b0bdbf9c6`. The unchanged build is kept next to it as
`build-cuda-vulkan/bin/llama-server.ref`.

What was tried, time per depth-mix launch in the real model (AMD alone, `GGML_VK_PERF_LOGGER=1`):

| Version | RMS_NORM form | CONCAT form |
|---|---|---|
| Old shader (scalar reads, group of 1024, two passes of 2.25 rounds) | 10.1 µs | 8.9 µs |
| Four elements per worker written as four scalar reads, rows kept in a local array | 9.5 µs | 9.7 µs |
| Same with real `vec4` reads, rows kept in a local array | 9.4 µs | 9.6 µs |
| `vec4` reads, rows read again in the second pass, group of 32 | 27.0 µs | 24.2 µs |
| ... group of 64 | 13.9 µs | 11.7 µs |
| ... group of 128 | 8.4 µs | 8.2 µs |
| ... group of 256 | 6.0 µs | 6.4 µs |
| ... group of 512 | 4.9 µs | 5.5 µs |
| ... group of 1024 (chosen) | **4.5 µs** | **5.3 µs** |

Lessons: the time follows the number of reads one worker makes in a row, so wide groups and `vec4` reads win; the
driver does not merge four neighbouring scalar reads into one; keeping 16 loaded rows in a local array is slow
(probably kept in memory instead of registers), reading them a second time is faster.

Whole model, `-ts 6,43`, 196608 context, standard test, 4 runs each, same binary with the switch:

| Depth mix | Read | Write |
|---|---|---|
| old (`GGML_VK_INKLING2_NO_MIX4=1`) | 589.0 | 61.3 |
| new | 593.1 | **62.9** (62.8, 62.6, 63.0, 63.0) |

Output checksum identical (`d0670fbcb6`). Self-checks: `test-backend-ops -o DEPTH_MIX` 28/28 with the new shader and
28/28 with the old one (3 cases added: a row length that is not a multiple of 4, and two rows longer than one round).

### 196K context filled almost completely (before this patch, `llama-server.ref` build)

`-ts 6,43`, 196608 context, prompt of 189,865 tokens, 200 tokens written: read 200.6 tok/s on average (952 s in
total), write 34.9 tok/s with all of it loaded. Memory afterwards: NVIDIA 5,422 MiB, AMD 15,713 MiB plus 834 MiB of
driver-managed system memory. The standard test right after it: 555 / 60.9. So 196K works when full.

## 2026-11-28 evening, faster RMS-norm shader (our patch 4)

Tree `/ai/llama.cpp-fusion`, branch `test-loads4`, commit `0789d7408`.

Per launch in the real model (`-ts 6,43`, 196608, `GGML_VK_PERF_LOGGER=1`): `RMS_NORM_MUL` (2304 elements, 139 per
token) 4.67 → 1.85 µs; `RMS_NORM` (2304) 3.29 → 1.99 µs. Sum of all AMD launches per token 13.02 → 12.15 ms.

Whole model, `-ts 6,43`, 196608 context, standard test, 4 runs each, same binary with the switch:

| Norm shader (new depth mix in both) | Read | Write |
|---|---|---|
| old (`GGML_VK_NO_RMS_NORM4=1`) | 592.8 | 62.9 |
| new | 595.2 | **64.3** (64.5, 64.1, 64.4, 64.1) |

Self-checks: `test-backend-ops -o RMS_NORM,RMS_NORM_MUL,ADD_RMS_NORM_MUL,RMS_NORM_MUL_ADD,RMS_NORM_MUL_ROPE` 774/774
with the new shader and 774/774 with the old one (28 `RMS_NORM_MUL` cases added).

Output check. The new norm adds up the squares in another order, so the last bits differ, and the written text
parts from the old one at a near-tie. `bench/probe_tokens.py` + `bench/compare_probes.py`, three prompts:

| Prompt | Compared | Same tokens up to | Probability difference where identical: median / 95% / max | At the split |
|---|---|---|---|---|
| 40 functions | reference vs new depth mix | all 256 | 0.00006 / 0.014 / 0.141 | no split |
| 40 functions | new depth mix vs + new norm | 15 | 0.00016 / 0.053 / 0.053 | ' total' 0.531 vs ' return' 0.457 → 0.484 vs 0.504 |
| 12 functions | reference vs new depth mix | 63 | 0.00095 / 0.044 / 0.071 | ' for' 0.460 vs '.' 0.381 → 0.371 vs 0.457 |
| 12 functions | new depth mix vs + new norm | 63 | 0.00073 / 0.045 / 0.074 | '.' 0.457 vs ' for' 0.371 → 0.404 vs 0.424 |
| 25 functions | reference vs new depth mix | all 200 | 0.00005 / 0.013 / 0.044 | no split |
| 25 functions | new depth mix vs + new norm | 15 | 0.00020 / 0.047 / 0.047 | ' total' 0.540 vs ' return' 0.449 → 0.464 vs 0.526 |

Both changes move near-ties by the same few points (the depth-mix change only reorders additions and moves one by
up to 0.14), and the typical difference is around 0.0001 to 0.001. Rounding noise, most likely made visible by the
8-bit context memory, where a change in the last bit of a value can move a stored number by a whole step.

## 2026-11-28 night, ROCm re-measured with steady clocks ("ROCm step 1")

`perf-mode on`. Stock upstream ROCm build `/ai/llama.cpp/build-hip` (8e23278c7, contains the CUDA/ROCm merges of
upstream #33060, `GGML_HIP_GRAPHS=ON`), against the current Vulkan build (`/ai/llama.cpp-fusion`, branch `test-loads4`).
Standard test, 3 runs each.

AMD card alone, 8192 context:

| Build / switch | Read | Write | AMD memory after load |
|---|---|---|---|
| ROCm, stock | 1,085.9 | 43.6 | 16,139 MiB |
| ROCm, recorded launches off (`GGML_CUDA_DISABLE_GRAPHS=1`) | 1,084.0 | 39.4 | 16,139 MiB |
| ROCm, merged small steps off (`GGML_CUDA_DISABLE_FUSION=1`) | 962.5 | 33.5 | 16,139 MiB |
| Vulkan, current patched build | 940.2 | **74.3** | 15,844 MiB + 521 MiB overflow |

While ROCm writes: AMD clock 2,600–2,643 MHz, 96–98% busy, 193 W; two processor threads are 95–100% busy. The old
ROCm number (43.6) was therefore correct; the clock does not flip when the card is that busy. ROCm cuts a token
into 2 pieces (processor lookup, ROCm0): no detours. Its memory: model 15,360 MiB on the card (469 MiB token table in
system RAM), working space 205 MiB at 8K.

Both cards, 6 layers on the NVIDIA card (`--device CUDA0,ROCm0 -ts 6,43`, combined build `/ai/llama.cpp-vkfix/build-dl`):

| Context | ROCm: read / write | Vulkan: read / write |
|---|---|---|
| 131072 | 638.9 / 41.5 | 585 / 60.4 (before patches 3 and 4; about 64 with them) |
| 196608 | does not start: the 1,511 MiB working space cannot be allocated on the AMD card | 594 / 63.9 |

Summary: ROCm reads 9–15% faster, writes 35–41% slower, and needs more memory (its working space at 196K is twice
Vulkan's 738 MiB), so the goal layout does not fit. A written token takes 22.9 ms on ROCm against 13.5 ms on Vulkan.
About 7.7 ms of each is the big matmuls, the rest is small launches: roughly 6 µs per launch on ROCm against 2 on
Vulkan (estimate from the totals).

## 2026-11-28 night, more Vulkan work after the goal

Fresh per-step timing of one written token, AMD card alone, build `0789d7408` (`GGML_VK_PERF_LOGGER=1`): 13.58 ms.
Expert matmuls 4.16 ms (NVFP4 2.32 + 1.41, q5_K 0.24, q8_0 0.19), 8-bit matmuls 3.01 ms (3072x2304 1.52, 2304x3072
0.76, 1024x2304 0.59, 384x2304 0.14), output layer 0.87 ms, loop controller 0.73 ms, sliding-window attention 0.59 ms,
depth mix 0.57 ms, copies 0.43 ms, short convolution 0.42 ms, norm with weight 0.28 ms, about 40 other kinds 2.5 ms.
Most small steps now take 1.8–2.3 µs each, which is the floor for a launch on this card.

### Work-group settings of the matrix-times-vector shaders (kept: our patch 5)

Per launch, AMD alone, with temporary switches:

| Setting | NVFP4 8x2304x2304 | NVFP4 8x2304x1152 | q8_0 3072x2304 | q8_0 2304x3072 | q8_0 1024x2304 | q8_0 384x2304 |
|---|---|---|---|---|---|---|
| default (group of 32; 4 rows per group for NVFP4, 1 for q8_0) | 52.8 | 32.0 | 15.85 | 15.94 | 6.50 | 3.00 |
| large groups (128) | 67.8 | 44.7 | 16.99 | 15.73 | 7.48 | 2.81 |
| NVFP4 rows 1 / 2 / 3 / 8 / 16 | 49.4 / **49.8** / 52.0 / 63.3 / 62.0 | 32.8 / 31.8 / 31.3 / 31.0 / 36.2 | | | | |
| q8_0 rows 2 / 3 / 4 / 6 / 8 | | | 15.93 / 15.46 / 14.51 / 15.40 / 16.21 | 15.64 / 14.77 / 14.95 / 14.89 / 15.99 | 5.73 / 6.40 / 6.29 / 9.22 / 8.49 | 3.21 / 4.94 / 4.56 / 6.81 / 8.20 |

Whole model at 196K (`-ts 6,43`): default 64.3; NVFP4 rows 2 → 65.0; NVFP4 rows 2 + q8_0 rows 2 → 64.5; NVFP4 rows 2 +
q8_0 rows 4 → 64.2. Only the NVFP4 setting helps the whole token, so only that became patch 5 (commit `56e5853f7`:
64.4 → 64.8 in a direct comparison, same output checksum, `MUL_MAT_ID` self-checks 1290/1290).

### Loop-controller shaders with `vec4` reads (tried, not kept)

Same recipe as patches 3 and 4 for both loop-controller shaders. Per logged step 7.53 → 6.75 µs (two launches each),
self-checks 8/8 for the new and the old path, but the whole model did not move: 65.0 against 65.1 at 196K, and the
rounding changed. Removed again. The cost of this step is two launches plus the wait between them, not the reads.

### What one layer's attention half consists of (from `GGML_SCHED_DEBUG=2`, layer 2, one token)

About 28 launches: depth mix, a copy of its result, norm with weight, K projection + short convolution, V projection
+ short convolution, Q projection, Q clip, Q rotation matmul, K clip, K rotation matmul, V norm, V rotation matmul,
two cache stores, bias-table pad, relative projection, its clip, bias-table matmul, sink projection, subtraction,
attention, V rotation matmul, gate projection, sigmoid, multiply, output projection, short convolution.
Candidates to merge next: bias table (pad + matmul + subtract, about 8.6 µs today), depth mix with its copy,
sigmoid with multiply.

## 2026-11-28 night, placing single layers on a chosen card (our patch 6, `LLAMA_LAYER_DEVICES`)

Build `/ai/llama.cpp-fusion`, branch `test-loads4`, commit `40b12a5e3`. All at 196608 context, `-ub 512`, `perf-mode on`.
The split (`-ts`) can only give each card one run of layers. `LLAMA_LAYER_DEVICES=first-last:device` moves single
layers afterwards. Inkling's full-attention layers are 5, 11, 17 and 23; layers 6–17 run three times per token.

Short prompt (standard test, 4 runs):

| Layers on the NVIDIA card | How | Pieces per token | Read | Write | NVIDIA / AMD after load, MiB |
|---|---|---|---|---|---|
| 0–5 (old layout) | `-ts 6,43` | 3 | 595.1 | 65.1 | 5,408 / 15,642 |
| 0–4 and 18 | `-ts 5,44` + `18:CUDA0` | 5 | 551.2 | 63.8 | 3,692 / 16,049 |
| 0–4, 18 and 19 | `-ts 5,44` + `18-19:CUDA0` | 5 | 513.3 | 62.3 | 4,266 / 15,470 |
| 0–3, 18 and 19 | `-ts 4,45` + `18-19:CUDA0` | 5 | 546.6 | 63.8 | 3,688 / 16,049 |
| **18–22** | `-ts 0,49` + `18-22:CUDA0` | 4 | 589.8 | **65.0** | 3,836 / 15,899 |
| 18–21 | `-ts 0,49` + `18-21:CUDA0` | 4 | 128.9 | 54.2 | 3,016 / 15,980 + 756 overflow: does not fit |
| 0–4 and the output layer | `-ts 5,44` + `48:CUDA0` | 4 | 576.9 | 60.4 | 3,556 / 16,159 |

Prompt of 103,065 tokens, 200 tokens written:

| Layers on the NVIDIA card | Read | Write | NVIDIA / AMD after the run, MiB |
|---|---|---|---|
| 0–5 (old layout) | 322.4 | 45.7 | 5,422 / 15,713 |
| 0–4 and 18 | 296.0 | 51.4 | 3,708 / 16,119 |
| **18–22** | **335.9** | **52.6** | 3,850 / 15,977 |

Best: **layers 18–22 on the NVIDIA card**. Same speed as the old layout on a short prompt, +15% writing and +4% reading
with 100K tokens loaded, and 1.9 GB of the NVIDIA card left free. The reason: no full-attention layer runs on the slow
card any more, and its working space no longer grows with the context (122 MiB instead of 1,433 MiB at 196K).
Each extra hand-over between the cards costs about 7% of reading speed and 2% of writing speed, which is why one
block (18–22) beats two blocks (0–4 and 18).

In every layout about 495 MiB of driver-managed system memory is in use after a long prompt; it is the same for all
of them and is not the AMD card overflowing.

Not measured: this layout with the context almost full, at 262K context, and with the draft model on the NVIDIA
card's free memory.

## 2026-11-28 18:40, SSD read speed (for models that do not fit in memory)

Drive: WD Blue SN5000 2TB, PCIe 4.0 x4 (link at full speed), XFS, scheduler `none`, read-ahead 128 KiB.
Measured with `bench/ssd_read_test.py` on part 2 of the Qwen3.8-Flash-Next file (46.5 GiB), reading straight from
the drive (O_DIRECT, the file cache is not used), 3 seconds per case. The Inkling server was loaded but idle.

| Read pattern | Readers | MiB/s | Reads/s |
|---|---|---|---|
| In order, 8 MiB | 1 | 4,093 | 512 |
| In order, 8 MiB | 4 | 4,720 | 590 |
| Random, 2 MiB (one expert per read) | 1 | 2,736 | 1,368 |
| Random, 2 MiB | 4 | 4,242 | 2,121 |
| Random, 2 MiB | 16 | 4,463 | 2,231 |
| Random, 2 MiB | 32 | 4,372 | 2,186 |
| Random, 128 KiB (like a memory-mapped file with read-ahead) | 1 | 690 | 5,519 |
| Random, 128 KiB | 6 | 2,546 | 20,371 |
| Random, 128 KiB | 32 | 3,923 | 31,382 |
| Random, 4 KiB (lookup-table rows) | 1 | 40 | 10,123 |
| Random, 4 KiB | 32 | 730 | 186,936 |

So an engine that reads whole experts with 4 or more readers gets about 4,300 MiB/s, roughly 2,200 experts per
second. A program that waits on single small reads gets 700 MiB/s per thread. One lookup-table row costs about
0.1 ms. Not measured: a long run (the drive may slow down when hot), and the speed while the processor is busy.

## 2026-11-28 19:25 to 19:50, Qwen3.8-Flash-Next first tests (3-bit file, plain llama.cpp `8e23278c7`)

Started with `bench/start-qwen.sh` (memory-mapped, lookup table on demand, 8K context). The 4-bit download was
running during all tests, so small differences mean nothing. Full-performance mode on.

First try failed: with `-ngl all` the automatic fit is skipped, the whole model went to the AMD card, system memory
ran out and the kernel killed the test server. The script now leaves `-ngl` unset, forbids overflow from the card
(`RADV_PERFTEST=nogttspill`) and runs the server in a systemd scope with a memory limit.

Automatic fit on the AMD card alone: experts of 10 layers on the card, 38 layers' experts in system memory
(about 37.5 GB), card 15,149 MiB used. Load time 20 to 35 s.

| Setup (AMD card alone unless noted, 6 threads unless noted) | Read | Write |
|---|---|---|
| Automatic fit, prompt of 2,386 tokens | 110.8 | **21.3** |
| Automatic fit, short prompt (272 tokens; used for all rows below) | 47 to 67 | 20.4 to 21.4 |
| 4 threads | 42 | 17.5 |
| 8 threads | 48 | 18.4 |
| 12 threads | 43 | 18.9 |
| 14 threads | 38 | 18.9 |
| 20 threads | 34 | 16.5 |
| Card margin 300 MiB instead of 1,024 (`-fitt 300`) | 40 | 19.8 |
| Both cards, AMD first (`Vulkan0,CUDA0`) | 38 | 18.4 |
| Both cards, NVIDIA first (`CUDA0,Vulkan0`): 14 layers' experts on cards | 27 | 20.4 |
| `--load-mode none` | did not load: the card ran out of memory | |
| **All experts in memory + 9.5 GB card cache, misses on the processor** (`-cmoe --moe-cache-mib 9500 --moe-cache-cpu-share 1`) | 62 | **25.1** (18.4 in the first run, cold cache) |
| Same cache, misses uploaded (`--moe-cache-cpu-share 0`) | 50 | 15.8 to 16.2 |
| Automatic fit + 4 GB cache, misses on the processor | 61 | 20.7 to 21.0 |

Where the time goes (automatic fit, about 47 ms per token):

- Steps on the card: about 16 ms per token in about 2,600 launches (measured with `GGML_VK_PERF_LOGGER`, which adds
  some overhead): other matmuls 9.3 ms, small steps 5.3 ms, output head 1.0 ms, expert matmuls 0.7 ms.
- One layer's experts on the card cost about 0.07 ms. One layer's experts on the processor cost about 0.8 ms
  (calculation plus two hand-overs). The 38 processor layers are about two thirds of the token time.
- While writing, the worker threads are about 44% busy, the card about 50% busy, the disk reads about 10 MiB/s
  (lookup-table rows). So the limit is the hand-over between card and processor, not either one alone.
- The NVIDIA card loaded and ran this model without the errors reported for its generation.

Not done: per-step profile of the processor side, 65K and 131K context, long prompts, chat-style test, the 8-bit
lookup table, TokenWing (built and file repacked, not run), the 4-bit file.

## 2026-11-28 20:25 to 20:50, Qwen3.8-Flash-Next with TokenWing on ROCm (3-bit file, AMD card alone)

TokenWing commit `2397632` (release 0.2.0), ROCm build `/ai/tokenwing/build-hip`, started with
`bench/start-tokenwing.sh`, the repacked file `...UD-IQ3_XXS.tokenwing.gguf` (same weights), 8K context, short
prompt (272 tokens), 256 tokens written, best of the warm runs. The download was still running.

One more plain llama.cpp number first: `-cmoe --moe-cache-mib 7000 --moe-cache-cpu-share 1` gives 22.0 write
(9.5 GB gave 25.1).

| TokenWing setup | Read | Write |
|---|---|---|
| Basic flags only (`--moe-stream model`) | 172 | 19.0 |
| Full flag set (profile `full` of the script), 6 threads | 133 to 155 | **27.1 to 27.2** |
| + its small card extras (`GGML_CUDA_*`) and sampling on the card | 155 | 27.4 |
| 8 threads | 156 | 27.6 |
| 12 threads | 155 | 28.1 |
| 4 whole expert layers on the card instead of 8 (pool of 73 experts per layer) | 130 | 27.9 |
| 0 whole layers (pool of 109 experts per layer) | 135 | 27.7 |
| 11 whole layers (does not fit; it fell back to fewer) | 157 | 25.4 |
| ROCm: wait by polling (`HSA_ENABLE_INTERRUPT=0`) | 155 | 26.4 |
| ROCm: polling + `HIP_FORCE_DEV_KERNARG=1` | 155 | 26.3 |
| ROCm: one hardware queue (`GPU_MAX_HW_QUEUES=1`) | 154 | 27.1 |
| Card graph optimizer (`GGML_CUDA_GRAPH_OPT=1`) | 155 | 27.2 |
| Recorded launches off (`GGML_CUDA_DISABLE_GRAPHS=1`) | 156 | 26.1 |
| Merged hyper-connection steps (`--moe-stream-hc-silu 1 --moe-stream-hc-q8 1`) | 155 | 27.9 |
| + AMD matrix kernel (`--moe-stream-hip-mmvq 1`) | 156 | 27.6 |
| + spin before wait (`--moe-stream-hip-sync 1`) | 156 | 27.7 |
| + 12 threads | 155 | **28.9** |

Default placement: 8 whole expert layers on the card (layers 0 to 7), a pool of the 44 most-used experts per layer
for the other 40 layers on the card (3.5 GiB), and all 512 experts of those 40 layers in system memory (39.3 GiB
of pools). Hit rate 100%: nothing is read from the SSD while it writes. Load time 10 to 20 s.

Where TokenWing's time goes (its own accounting, `--moe-stream-timing 1`, 33.5 ms per token at 28.2 tok/s):

- The card is busy 29.1 ms per token.
- The processor computes for 12.3 ms per token.
- Hand-overs take 20.1 ms per token, of which 18.9 ms is the processor waiting for the card.
- These overlap. The card is busy 87% of the time, so the card side under ROCm sets the speed. That is why
  thread counts and the split of card memory change almost nothing.
- 211 of the 400 expert picks per token in the streamed layers are served by the pool on the card (53%).

ROCm against Vulkan, same card, per step (ROCm from TokenWing's `GGML_CUDA_PROFILE=1`, which switches recorded
launches off; Vulkan from plain llama.cpp's `GGML_VK_PERF_LOGGER`):

| Step | ROCm, µs | Vulkan, µs |
|---|---|---|
| Add, scale, sigmoid and similar | 7.3 to 7.5 | 1.9 to 2.4 |
| RMS norm | 9.0 | 6.0 |
| Hyper-connection matrix steps (8-bit, 10240 x 320) | 18 to 22 | 8 to 9 |
| Attention and state matrix steps (6-bit) | 32 to 59 | 30 to 53 |
| Output head | 939 | 944 |

Big matrix steps cost the same. Small steps cost about three times more on ROCm, as measured with Inkling the
night before. A token has several thousand small steps.

## 2026-11-28 20:55 to 21:15, Qwen3.8-Flash-Next: both cards in TokenWing, and ROCm against Vulkan

Two-card build of TokenWing: `/ai/tokenwing/build-dl` (ROCm and CUDA as loadable modules; configure flags as the
ROCm build plus `-DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=ON
-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75`). It lists `CUDA0` (GTX 1660 SUPER) and `ROCm0` (RX 6950 XT).
All rows: 3-bit file, 8K context, 12 threads, flags of profile `full` plus `--moe-stream-hip-mmvq 1
--moe-stream-hc-silu 1 --moe-stream-hc-q8 1 --moe-stream-hip-sync 1`.

| TokenWing setup | Read | Write |
|---|---|---|
| Two-card build, AMD card only (`--device ROCm0`) | 155 | 28.1 |
| Both cards, the 1660 runs whole layers 45 to 47 (`--device ROCm0,CUDA0 -ts 1,0 --moe-stream-gpu-layers-device CUDA0=auto`) | 133 | 27.0 |
| Both cards, the 1660 holds only the experts of layers 0, 1, 8, 10, 13 (`CUDA0=8,10,13,0,1`) | 104 | 27.2 |
| ROCm build, AMD only, look 1 layer ahead (`--moe-stream-lookahead 1`) | 153 | **29.9** |
| ROCm build, AMD only, no look-ahead (`--moe-stream-lookahead 0`) | 155 | **29.9** |
| Same, and `--moe-stream-prefetch 0` | 158 | 28.0 |

Both cards work together in one TokenWing process, in both arrangements, with no errors. It is not faster: the
AMD card's own work under ROCm sets the speed, the processor already waits for it, so moving experts off the
processor gains nothing, and every layer on the 1660 adds a hand-over.

Plain llama.cpp `8e23278c7`, the same engine on both paths (third run of each, file cache warm):

| Setup | Vulkan: write | ROCm: write |
|---|---|---|
| Automatic fit | 21.3 | 19.8 |
| `-cmoe --moe-cache-mib 9500 --moe-cache-cpu-share 1` | 25.1 | 23.3 |

So for this model ROCm is about 7% slower than Vulkan in the same engine (with Inkling it was 35 to 41%), because
here the card is only part of each token. TokenWing on ROCm (29.9) is ahead of both.

ROCm profile of TokenWing grouped by part of the model (`GGML_CUDA_PROFILE=1`, per written token; profile mode
adds an event per node, so the absolute times are too high, the shares are what counts):

| Group | ms per token | Steps per token |
|---|---|---|
| Hyper-connection (named steps only) | 9.4 | 716 |
| Unnamed small steps (add 315, unary 298, scale 228, small matrix 166 per token) | 11.0 | 1,165 |
| Steps that work on 2 or more rows (norms over the four streams, state blocks, weighted sums) | 11.2 | 1,369 |
| Router and shared expert | 6.5 | 466 |
| Views and reshapes (cost nothing in a normal run) | 3.1 | 693 |
| Prediction of the next experts | 2.8 | 316 |
| State blocks | 2.7 | 106 |
| Experts in the card pool | 2.5 | 115 |
| Full attention | 1.7 | 59 |
| Output head | 0.9 | 1 |

About 4,000 real launches per written token. The hyper-connection machinery (two mixes per layer over four
streams: norm, down and up matrix, gate, inject, combine, adds) is the largest part and the first thing to merge.

## 2026-11-28 21:25 to 21:40, Qwen3.8-Flash-Next 4-bit file (UD-Q4_K_XL) in TokenWing on ROCm

The 4-bit file: parts 1 to 3 downloaded and checked against the publisher's SHA-256 values (all OK); part 4 is the
same 4-bit lookup table we already had. Formats: expert input matrices Q4_K (47 layers) and Q5_K (layer 2), expert
output matrices Q5_1 (43 layers) and Q8_0 (5 layers), everything else Q8_0. One layer's experts are 1.5 to 1.9 GiB.

Prepared for TokenWing as two files (`/ai/models/Qwen3.8-Flash-Next-UD-Q4_K_XL/prep-tokenwing.sh`): merge the four
parts, split so that the lookup table is alone in file 2, repack file 1
(`...UD-Q4_K_XL.tokenwing-00001-of-00002.gguf`, 82.5 GB; read-back check: all tensor bytes identical). File 2 is a
link to the table, so another table can replace it without repacking.

All rows: 8K context, 12 threads, profile `full` plus `--moe-stream-hip-mmvq 1 --moe-stream-hc-silu 1
--moe-stream-hc-q8 1 --moe-stream-hip-sync 1`, short prompt, 256 tokens written. The time columns are TokenWing's
own accounting for the last run (`--moe-stream-timing 1`); they overlap.

| Setup | Read | Write | Card busy, ms | Processor, ms | Disk wait, ms | Expert picks served by memory / card / disk |
|---|---|---|---|---|---|---|
| AMD alone, automatic: 4 whole layers + pool of 23 experts per layer | 96 | 21.6 to 21.8 | 31.6 | 20.7 | 0.94 | 54.0% / 44.3% / 1.69% |
| AMD alone, no whole layers: pool of 66 experts per layer (`--moe-stream-gpu-layers 0`) | 99 | 23.7 | 32.7 | 15.5 | 1.17 | 35.6% / 63.0% / 1.41% |
| Both cards: the 1660 runs layers 46 and 47, AMD pool of 75 per layer | 109 | 23.1 | 32.6 | 13.5 | 0.50 | 32.9% / 66.3% / 0.85% |
| Both cards, look 1 layer ahead (`--moe-stream-lookahead 1`) | 110 | **24.1** | 28.9 | 13.5 | 0.55 | 33.3% / 66.0% / 0.73% |

- System memory holds 322 of the 512 experts per layer (41 GiB of pools); the rest comes from the SSD when picked.
  Only 0.7 to 1.7% of the picks need the disk, about 43 MiB per token, and the waiting is about 1 ms per token.
  So streaming from the SSD costs almost nothing here.
- The card is busy 29 to 33 ms per token in every setup, as with the 3-bit file. The card side under ROCm sets
  the speed for both files.
- A pool of most-used experts on the card serves more picks than whole layers do (63% against 44%).
- The 1660 is worth little so far (23.7 alone against 23.1 to 24.1 with it; differences of 1 tok/s are within the
  run-to-run spread). It does halve the picks that need the disk.
- The answers are the same code as with the 3-bit file on this test prompt.

Not done: plain llama.cpp with the 4-bit file, longer context, long prompts, the 8-bit lookup table.

## 2026-11-28 21:45 to 22:15, ROCm merged steps: what one written token launches, and a first patch

4-bit file in TokenWing, AMD card alone, card memory as a pool only (`--moe-stream-gpu-layers 0`), look-ahead 1,
8K context, 12 threads. Best speed in this setup: 24.9 to 25.2 tok/s.

Step list of one written token (`GGML_SCHED_DEBUG=2`): 5,927 graph nodes, 5,684 of them on the card (the card code
merges some of these when it runs them), 243 on the processor, 50 hand-overs each way. By kind: add 1,228, matrix
products 1,022, multiply 561, scale 506, RMS norm 303, sigmoid 277, copy-to-contiguous 225, SiLU 181, row lookups 160.

Findings:

- TokenWing already merges most of the hyper-connection chain for a layer's own two mixes: norm with its gain,
  scale with SiLU, the gated mean (`DSV4_HC_PRE`), and scale + sigmoid + scale + combine (`DSV4_HC_POST`).
- Its expert prediction builds one more hyper-connection mix per layer, and there it used the plain steps (about
  11 launches where the merged ops need 2), because the merged ops register themselves and the prediction's
  tensors may go unused.
- Look-ahead 1 and 0 give the same speed and the same card time on the 4-bit file (25.0 tok/s, 29.0 ms).

Patch `patches/tokenwing/0001-qwen4exp-fused-hc-ops-in-the-guess-path.patch` (base in `patches/tokenwing/BASE`):
the prediction path uses the merged ops without registering them. Switched on with `MOE_STREAM_GUESS_HC_FUSED=1`,
off by default. Alternating runs:

| Merged steps in the prediction path | Write (runs 2 to 4) | Card busy per token |
|---|---|---|
| off | 24.0 / 24.8 / 24.7 | 29.0 ms |
| on | 24.8 / 25.1 / 25.2 | 28.1 ms |
| off | 24.7 / 24.9 / 25.0 | 29.0 ms |
| on | 24.8 / 25.2 / 25.2 | 28.0 ms |

The answer text is the same with it on and off. Gain: 1.0 ms of card time per token, about 1% in speed.

What this teaches: the patch removes about 350 launches and saves 1.0 ms, so a small launch costs about 3 µs on
ROCm in a normal run (recorded launches on). The profiler's 7 µs was inflated by its own events. Merging small
steps therefore pays little here. The card's 28 ms per token is mostly matrix-vector products: about 1,000 per
token at 10 to 60 µs each.

Prediction settings tried on the 4-bit file (with the patch on):

| Setting | Write | Card busy | Total per token |
|---|---|---|---|
| Default of the profile (prediction through the shared expert) | 25.2 | 28.0 ms | 38.1 ms |
| Prediction from the layer's own input (`--moe-stream-pred-shared 0 --moe-stream-hc-share 0`) | 24.0 | 26.2 ms | 40.2 ms |
| No plan and no early work on the card (`--moe-stream-plan 0 --moe-stream-needed-early 0` and what depends on them) | 18.6 | 25.2 ms | 52.0 ms |

Less prediction means less work for the card but a slower token: the card and the processor then overlap less.

## 2026-11-28 22:20, TokenWing on Vulkan (4-bit file, AMD card)

Build `/ai/tokenwing/build-vulkan` (`-DGGML_VULKAN=ON`, otherwise as the ROCm build), same flags as the best ROCm
run plus `--moe-stream-vram-chunk auto` (AMD under Vulkan allows 4 GiB per buffer, so the pool is split).

| Path | Read | Write | Processor per token | Expert picks served by memory / card / disk |
|---|---|---|---|---|
| ROCm (with patch 1) | 99 to 110 | **25.2** | 15.0 ms | 35% / 63% / 1.2% |
| Vulkan | 71 to 81 | **14.2** | 34.4 ms | 94.1% / 3.6% / 2.3% |

It loads and gives the same kind of answer, but its log lists what is missing on Vulkan:

- No early work on the card while the processor computes ("the GPU backend has no guess-mark functions").
- The card pool cannot follow the text ("no device-wide wait"), so it keeps a fixed set of 22 experts per layer
  in id order. Only 3.6% of the picks hit it, so the processor computes almost every expert (34 ms per token).
- The parallel card pass and the prompt split are off for the same reason.
- "fused top-k mask not supported" (its Vulkan code is older than our plain llama.cpp).
- Direct reads fall back to buffered reads ("Bad address").

So TokenWing's speed comes from card features that exist only for CUDA and ROCm. For this engine ROCm is the
right path; Vulkan's cheaper small steps do not make up for it.

## 2026-11-28 22:10 to 23:20, 4-bit Qwen3.8-Flash-Next in TokenWing: 196K context, both cards, real prompts, custom card code

Model name on the server: `...UD-Q4_K_XL-ple8.tokenwing-00001-of-00002.gguf` = the 4-bit file with the **8-bit lookup
table** as part 2 (a stamped copy of the downloaded table; the answer text is the same as with the 4-bit table).

### Short repeated prompt (272 tokens), 256 tokens written

| Setup | Context | Write, tok/s | Card busy | Processor | Picks served by memory / card / disk |
|---|---|---|---|---|---|
| AMD alone, pool only | 8K | 24.9 to 25.3 | 27.4 to 28.0 ms | 15.0 ms | 35% / 63% / 1.2% |
| Both cards, the 1660 holds experts of layers 5, 6, 7 (4.7 GB) | 8K | **25.8 to 26.0** | 28.2 ms | 13.2 ms | 33% / 66% / 0.6% |
| AMD alone, pool only | 196K | 22.0 to 22.3 | 27.2 ms | 18.5 ms | 43% / 55% / 2.2% |
| Both cards, the 1660 runs whole layer 47 (auto) | 196K | 21.8 | 28.0 ms | 18.7 ms | 44% / 54% / 2.3% |
| Both cards, the 1660 holds experts of layers 5, 6 (3.7 GB) | 196K | **22.9 to 23.1** | 27.9 ms | 17.5 ms | 43% / 55% / 1.5% |

At 196K the context cache takes about 2.7 GiB of the AMD card, so its pool shrinks from 66 to 43 experts per layer.

### This benchmark flatters

The card pool follows the text, and the benchmark repeats the same text, so the pool ends up holding exactly the
experts this text needs. With other text it does not:

| Test (196K context, both cards) | Write, tok/s | Processor | Picks served by memory / card / disk |
|---|---|---|---|
| Code prompt of 2,400 tokens, 256 tokens written | 17.8 | 27.0 ms | 66% / 28% / 5.9% |
| Same, 1,024 tokens written | 19.2 to 19.7 | 23.2 ms | 58% / 40% / 2.0% |
| Chat tasks (code, edit, explain), 300 tokens each | 16.3 to 18.3 | | |
| Through the daily port: tool call 44 tokens / coding answer 421 tokens | 15.3 / 17.6 | | |

So in real use the 4-bit file writes at about 17 to 20 tok/s. Reading a 2,400-token prompt: about 190 to 200 tok/s.

Settings that did not fix the drop after a prompt (all 15.6 to 18.5 tok/s): pool not lent to the prompt, stronger
refill at the end of a prompt, faster pool follow, a pool started from a ranked list of the most-used experts
(`make-vram-list.py` next to the model, built from TokenWing's saved usage tables), a fixed pool from that list.
From the usage tables (11 million picks): the top 43 experts per layer cover 44% of the picks, the top 66 55%,
the top 100 66%, the top 150 78%, the top 293 95%.

### Guessing ahead from the context (no draft model)

`--spec-type ngram-mod`: 16.1 to 16.4 on the code prompt, 17.2 on the chat tasks. `ngram-map-k` (8-token match,
16-token draft): 15.9 and 17.8. No gain over 17.8 and 17.5 without it.

The reason, measured with TokenWing's `llama-moe-decode-batch` (real consecutive tokens fed K per call):

| Tokens per call | ms per call | ms per token |
|---|---|---|
| 1 | about 38 to 40 in the server (51 to 54 in this tool) | |
| 2 | 84.5 | 42.2 |
| 4 | 123.5 | 30.9 |
| 8 | 198.5 | 24.8 |

A call costs about 46 ms plus 19 ms per token. Two or three guessed tokens per call save nothing; only long
accepted guesses (copied code) pay. A draft head that guesses 2 to 3 tokens would not gain speed in this engine as
it is.

### Custom card code

- Patch 2, warps per row on this card generation: 1: 24.9, 2: 25.2, 4: 24.7 to 25.2, 8: 24.6 tok/s. Set to 2.
- Patch 3, hyper-connection matvecs merged with their small steps (`GGML_CUDA_QWEN4_HC_FUSE=1`): real launches
  per token 2,789 -> 2,385. Speed: off 24.3 to 25.2, on 24.0 to 24.9. Card busy: off 27.2 to 27.4 ms, on 27.9 ms.
  No gain: in a normal run a small launch costs only about 3 µs, and the new gate kernel (23 µs) is no faster than
  the two tuned steps it replaces (14 + 8 µs in the profiler).
- Profile of the 4-bit file (`GGML_CUDA_PROFILE=1`): 2,789 real launches per token; 227 big matrix products (8 MB
  and more) at 375 to 560 GB/s, close to the card's memory speed; about 800 small and medium matrix products at 8
  to 20 µs each; about 1,750 other small steps.

### Where a token's time goes, and what it means

Per layer the card does its fixed work (about 0.58 ms), then the processor computes the experts that are not on a
card (about 0.2 to 0.5 ms, partly overlapped). 48 layers give 37 to 55 ms per token.

- The processor reads about 0.5 GB of expert weights per token from system memory when the cards serve 63% of the
  picks, and about 1 GB when they serve 30%. That is the speed limit of the DDR4 memory; more threads do not help.
- The cards can hold about 14 to 16 GB of the 73 GB of 4-bit experts.
- Not reached: 30 tok/s. Best: 26.0 on the repeated test at 8K, 17 to 20 with real prompts at 196K.

### Serving it

`server/qwen-tokenwing.sh` (installed as `/ai/models/qwen-tokenwing start|stop|status`): the best setup on the
daily port 9931, model name `Qwen3.8-Flash-Next`, 196K context, both cards, same API key as the daily server.
Checked through the port: a tool call comes back correctly, thinking is separated from the answer. OpenCode on the
Mac lists it as `llama/Qwen3.8-Flash-Next`.

## 2026-11-28 23:20 to 23:50, 4-bit Qwen3.8-Flash-Next: last checks on the processor side and on the prediction work

All at 8K, both cards (the 1660 holds the experts of layers 5, 6, 7), short repeated prompt.

| Change | Write, tok/s | Card busy | Processor |
|---|---|---|---|
| 12 threads (reference) | 25.8 to 26.0 | 28.2 ms | 13.2 ms |
| 14 threads | 25.4 to 25.8 | 28.2 ms | 13.8 ms |
| 16 threads | 25.6 to 25.8 | 28.2 ms | 13.7 ms |
| 20 threads | 24.0 to 24.1 | 28.2 ms | 14.5 ms |
| 12 threads + huge pages for the expert pools (`--moe-stream-hugepages 1`) | 24.8 to 25.1 | 28.2 ms | 13.7 ms |
| Shared expert first but a cheap prediction (`MOE_STREAM_SHEXP_FIRST_ONLY=1`, part of patch 1 now) | 24.4 to 24.5 | 26.5 ms | 13.8 ms |

- The processor's expert work does not get faster with more threads or huge pages: it is at the speed of the system
  memory. The memory is four DDR4 modules (8 + 16 GiB per channel, mixed kits) running at 3200 MT/s in dual channel.
- Less prediction work lowers the card's time by 1.6 ms, but the token gets 1.5 ms slower: the processor then waits
  longer for the card. The engine's parts are balanced against each other; cutting one alone does not help.

Profile of a 2-token call against a 1-token call (`llama-moe-decode-batch` with `GGML_PROFILE=1
GGML_PROFILE_HANDOFF=1 MOE_STREAM_PROFILE_TOKENS=1`; the profiler slows both):

| Tokens per call | Total | Processor | Card | Copies | Waits |
|---|---|---|---|---|---|
| 1 | 54.2 ms | 31.8 | 28.4 | 3.6 | 17.2 |
| 2 | 85.7 ms | 43.8 | 33.8 | 6.9 | 32.2 |

With one token the processor and the card overlap (31.8 + 28.4 is more than the 54.2 total). With two tokens they
do not (43.8 + 33.8 is less than the 85.7 total): TokenWing runs a call of several tokens through its prompt path,
where they take turns. The card's own time grows by only 5 ms for the second token, so a multi-token call could
cost about 24 + 13 ms per token if it used the overlap of the one-token path. That is the change that would make a
draft head pay; it is deep work in the engine.

## 2026-11-29 00:00 to 00:25, 4-bit Qwen3.8-Flash-Next: the processor's expert step waits for system memory

Setup as the best run before (8K, both cards, the 1660 holds the experts of layers 5, 6, 7, short repeated prompt;
24.4 to 24.7 tok/s today). A test switch in the processor code (`MOE_STREAM_TEST_TOUCH`, in `ggml-cpu.c`) times the
two expert steps of every layer between barriers; with value 1 every thread first reads the bytes of its share of the
chosen experts (one word per cache line) and computes after that.

| Per layer, mean of 33,600 layers | Gate + up step | Down step | Both |
|---|---|---|---|
| As it is (the step reads the weights from system memory while it computes) | 225.5 µs | 139.8 µs | 365 µs |
| Read first: time of the read | 170.2 µs (7.32 MB, 43.0 GB/s) | 120.5 µs (5.08 MB, 42.2 GB/s) | 291 µs |
| Read first: time of the compute that follows (weights now in the processor's cache) | 100.2 µs | 59.4 µs | 159 µs |

- The processor computes about 4 experts per layer here, 12.4 MB of 4-bit weights. System memory delivers 43 GB/s
  with 12 threads; the step as it is runs at 34 GB/s. With the weights already in the cache the same step runs at
  78 GB/s: 2.3 times faster.
- So the processor's expert work is not slow because of its arithmetic. It waits for system memory. If the weights
  are read into the cache before the step starts, a layer saves up to 206 µs: up to 9.9 ms of the 38 ms per token.
- The card works about 0.4 ms per layer before the step can start, and the processor's threads are idle in that
  time. TokenWing already predicts the next layer's experts on the card and hands the list to a helper thread.

Our patch 4 (written, built, not measured yet): the helper posts the memory of the predicted experts that the
processor will compute (in the memory pool, not on a card), gate and up first, then down. `MOE_STREAM_WARM=1`
switches it on. Two forms of reader: the idle worker threads of the processor backend (needs a build without OpenMP,
`/ai/tokenwing/build-dl-noomp`), or dedicated reader threads (`MOE_STREAM_WARM_THREADS=N`, any build). First run
in the OpenMP build: the helper posts 4.19 experts per layer (of the 10 predicted, 5.69 are on a card and 0.12 not
in memory), but nothing read them, because OpenMP owns the worker threads there. That is what the second form and
the second build are for. The measurement had to stop here: the daily server was started on both cards.

The server's stop at 23:30 on 2026-11-28 was a `shutdown now` typed in a terminal (system log), not a memory problem.

## 2026-11-29 08:30 to 08:40, cache warm-up measured on the 3-bit file (patch 4)

The 4-bit folder (`Qwen3.8-Flash-Next-UD-Q4_K_XL`) was no longer on the server in the morning, so the first
measurement of patch 4 is on the 3-bit file (UD-IQ3_XXS). 8K context, both cards (the 1660 holds the experts of
layers 5, 6, 7), short repeated prompt, 12 threads.

| Build | Warm-up | Write, tok/s | Total per token | Card busy | Processor |
|---|---|---|---|---|---|
| `build-dl` (OpenMP) | off | 30.6 | 31.0 ms | 27.5 ms | 7.0 ms |
| `build-dl` (OpenMP) | 6 reader threads (`MOE_STREAM_WARM_THREADS=6`) | 29.9 | 32.0 ms | 27.6 ms | 6.7 ms |
| `build-dl-noomp` | off | 30.7 | 30.8 ms | 27.5 ms | 6.0 ms |
| `build-dl-noomp` | the idle worker threads read (`MOE_STREAM_WARM=1`) | 30.8 | 31.1 ms | 27.4 ms | 5.0 ms |

- The warm-up works as built: per layer the helper posts 2.98 experts (5.9 MB), and 97% of that is read before the
  step starts. Of the experts the processor then computes, 56.7% had been posted (the prediction names the others
  wrongly or not at all).
- With the worker threads reading, the processor's expert work drops from 6.0 to 5.0 ms per token. Extra reader
  threads on other cores help little (7.0 to 6.7 ms) and cost speed: they take processor time, and data in another
  core's cache is slow to fetch.
- The speed does not change on this file. Its experts are small, the cards serve 76% of the picks, and the token's
  time is the card's time (27.5 of 30.8 ms). The warm-up pays where the processor sets the pace: the UD-Q4_K_XL
  file (processor 14 ms per token, card hits 65%), and any file after a long prompt, when the cards serve fewer picks.
- The build without OpenMP is slightly better by itself (processor 6.0 against 7.0 ms).

## 2026-11-29 08:45 to 09:45, uncensored Qwen3.8-Flash-Next (AD-3.86bpw-IQ4_XS) in TokenWing

File: `AtomicChat` uncensored build, 80 GB in 3 parts, repacked into
`/ai/models/Qwen3.8-Flash-Next-Uncensored-IQ4_XS-tokenwing/` (file 1 = everything but the lookup table, 53.3 GB,
all tensor bytes checked identical; file 2 = the lookup table, Q4_1, 32 GB). Script: `/ai/models/prep-uncensored-tokenwing.sh`.
What is inside (`bench/tensor_types.py`): down IQ4_NL (4.5 bits), gate and up IQ2_XS (2.3 bits) in layers 4 to 39 and
IQ3_XXS in the other 12, dense Q8_0. One expert is 1.8 to 2.1 MB (3.1 MB in UD-Q4_K_XL). So its experts are closer
to the 3-bit Unsloth file than to a 4-bit one.

All runs: both cards, `build-dl-noomp`, the 1660 holds the experts of layers 4 to 7 (four fit; with them every other
expert fits in system memory: 512 slots x 44 layers = 41 GiB), 12 threads unless said.

| Setup | Context | Test | Write, tok/s | Card busy | Processor | Picks: memory / card |
|---|---|---|---|---|---|---|
| As the old 4-bit setup (1660: layers 5, 6, 7) | 8K | short repeated | 28.1 | 29.3 ms | 6.5 ms | 23% / 77% |
| 1660: layers 4 to 7 | 8K | short repeated | 28.7 to 29.0 | 29.1 ms | 6.0 ms | 25% / 75% |
| 1660: auto (takes whole layers 45 to 47) | 8K | short repeated | 27.0 | | | |
| 1660: layers 4 to 7 | 196K | short repeated | 28.2 | 28.9 ms | 8.5 ms | 36% / 64% |
| 1660: layers 4 to 7 | 196K | chat tasks (`bench_chat.py`) | 27.0 | 28.8 ms | 8.7 ms | 33% / 67% |
| + cache warm-up (`MOE_STREAM_WARM=1`) | 196K | chat tasks | **27.5** | 28.9 ms | 6.3 ms | 32% / 68% |
| Prediction switched off (`--moe-stream-prefetch 0`) | 8K | short repeated | 29.7 | 25.8 ms | 6.4 ms | |
| Cheap prediction (`MOE_STREAM_GUESS_CHEAP=1`, patch 5) | 8K | short repeated | 29.5 to 29.8 | 26.3 ms | 6.2 ms | |
| No prediction, overlap kept (`MOE_STREAM_GUESS_CHEAP=2`), 14 threads | 8K | short repeated | **30.2** | 25.9 ms | 5.8 ms | 25% / 75% |
| Cheap prediction, 14 threads | 196K | short repeated / chat tasks | 27.4 / 26.6 | 26.1 ms | 8.5 ms | 37% / 63% |
| Real prediction + warm-up | 8K | short repeated | 29.0 | 29.1 ms | 5.0 ms | |
| Look-ahead 2 with the combined prediction (the profile's default) | 8K | short repeated | 27.0 | 32.0 ms | | |

- With this file the token's time is mostly the card's (about 29 of 33 ms), at any context: 196K costs almost nothing
  (28.2 against 28.7), and fresh prompts cost little (27.0). The old 4-bit file dropped to 17 to 20 there.
- Every expert is in system memory, so the prediction of the next layer's experts has nothing to fetch. It costs the
  card 3 ms per token. Without it the card needs 26 ms, but the gain is only 1 ms per token, because then the
  processor's expert step (6 ms per token) is the slower side of each layer. At 196K the processor computes more
  picks (37%), is the slower side anyway, and the real prediction with the warm-up is better.
- Threads 8 / 10 / 12 / 14 with the cheap prediction: 29.2 / 29.7 / 29.5 / 29.9. Three work pieces per thread: 29.1.
- Processor step per layer on this file (`MOE_STREAM_TEST_TOUCH`): gate + up 101 µs (80 µs with the weights in
  cache: the 2-bit decode is arithmetic), down 78 µs (35 µs with the weights in cache: it waits for memory).
  Prefetching the down weights during the gate + up step: 157 + 32, 133 + 47, 124 + 58 µs for every, every 2nd,
  every 3rd row. The sum stays at 180 µs: both steps share one memory bus. Dropped.
- A call with several tokens (`llama-moe-decode-batch`, AMD card alone): 1 token 34.5 ms, 2: 74.1, 3: 110.5,
  4: 145.6 ms. About 36 ms per token whatever the count, so guessed tokens cost as much as written ones and a draft
  head cannot pay in this engine as it is.
- The 1.6 ms per token outside the engine's own count: 1.2 ms is the card finishing the output layer (a 644 MB
  table over the whole vocabulary), 0.4 ms the server. Sampler settings make no difference. Step-list reuse works
  (506 of 513 tokens; switching it off costs 2.5 tok/s).

### What one launch costs on this card (ROCm 7.2.1, stand-alone test programs in `/ai/tokenwing-tests/`)

| Way of launching a small kernel | µs per launch until the card is done |
|---|---|
| Plain, one queue | 3.1 |
| Recorded once and replayed (HIP graph) | 2.4 |
| "Any order" flag (no wait for the kernel before it; only for independent kernels) | 2.0 |
| Two / three / four queues at once | 1.8 / 1.2 / 1.65 |
| A hand-over to a second queue and back (2 events, 2 waits) | about 15 per round trip |

- TokenWing already replays recorded lists on ROCm (97.5% of the launches in a reply), so its about 2,740 launches
  per token cost at least 6.7 ms. No runtime setting lowers the 2.4 µs (graph batch size, segment scheduling,
  kernel-argument settings, flush scope: all the same or worse).
- More queues help only for long independent pieces, because the hand-over costs as much as five launches. A layer
  has no such pieces. The "any order" flag cannot be used inside a recorded list (web research, 2026-11-29: the
  runtime sets the wait bit on every recorded packet).
- So on the card the only lever left is fewer launches or less work, which is what patch 5 does.

Open: patch 5 is not verified numerically. The engine's text differs from run to run even without any change (card
and processor round differently, and which of them computes an expert depends on timing), so the check has to compare
next-token probabilities (`probe.py` in the session's scratch folder was started for this and interrupted).

## 2026-11-29 09:50 to 10:40, DeepSeek V4.1 Flash 1017 (uncensored Coder build) in TokenWing

File: `Abiray/DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-Coder-GGUF`, 5 parts (72.1 GB) + the Engram lookup table
(110.6 GB). What is inside: 40 layers, width 5120, 192 experts per layer (6 used per token), expert width 2304,
one expert 7.7 to 9.4 MB (gate and up IQ1_M / IQ2_XXS / IQ2_XS, down IQ1_M / IQ2_XXS / IQ2_XS), experts 61.5 GiB
in all, dense weights 5.8 GiB (Q5_K), lookup table 256 x 768,022,850 in IQ4_NL (105.5 GiB, read row by row).

TokenWing v0.2.0 did not know this model type (`deepseek41`). Its code is mainline llama.cpp of about 23 to 27
October with the 4.1 parts missing, so the port is mainline's own change for the type merged in (patch 0006,
`patches/tokenwing/README.md`). The repack for TokenWing needed a tool of our own, because `llama-gguf-split --merge`
holds every tensor in memory and the lookup table is 105 GiB: `server/gguf_join_parts.py` joins parts 1 to 5 through
memory maps, the lookup table file is used as it is (a copy that shares its data blocks, renumbered "2 of 2").
Script: `server/prep-deepseek41-tokenwing.sh`, result in `/ai/models/DeepSeek-V4.1-Flash-1017-Uncensored-Coder-IQ2_XXS-tokenwing/`
(72.1 GB, all tensor bytes checked identical).

| Engine and setup | Context | Test | Read | Write, tok/s | Card busy | Processor | Picks: memory / card / disk |
|---|---|---|---|---|---|---|---|
| TokenWing, no streaming (plain load, AMD card) | 8K | two chat questions | 2 | 0.8 to 1.1 | | | |
| TokenWing streaming, basic settings, AMD card | 8K | two chat questions | 8 | 5.5 to 6.2 | 68.8 ms | 69.3 ms | 96% / 0% / 4.2% |
| TokenWing streaming, full settings, both cards (1660: layers 0, 1, 2) | 8K | two chat questions | 13 | 8.4 to 12.3 | 50.1 ms | 27.2 ms | 39% / 60% / 1.8% |
| same, prompt pieces of 2,048 tokens (`-ub 2048`) | 196K | two chat questions | 13 | 7.8 | 79.4 ms | 45.5 ms | 74% / 25% / 1.6% |
| same, prompt pieces of 512 tokens (`-ub 512`) | 196K | short repeated prompt | 28 | **13.5** | 38.5 ms | 24.4 ms | 40% / 59% / 1.3% |
| same, prompt pieces of 128 tokens | 196K | short repeated prompt | 27 | 13.5 | 45.4 ms | 23.9 ms | 42% / 58% / 0.7% |
| same (`-ub 512`), 6 GiB memory margin | 196K | prompt of 2,400 tokens, 200 written | **52** | **9.7** | 65.7 ms | 35.0 ms | 60% / 38% / 2.2% |
| daily port (`deepseek-tokenwing`): tool call / coding answer | 196K | through the API | 21 / 16 | 10.2 / 9.7 | | | |

- At 196K the card's work buffer is sized for the prompt piece: 7.2 GiB with pieces of 2,048 tokens, 1.1 GiB with
  512. With 2,048 only 3 experts per layer are left in the card pool (23 to 27 with 512).
- Reading a 2,400-token prompt needs about 2 GiB more system memory than writing. With the engine's usual 2 GiB
  margin the server hit its own memory limit and was stopped (only the server; the limit is there for that).
  A margin of 5 to 6 GiB is enough (`--moe-stream-ram-free`).
- Features that are off for this model type, by the engine's own word: word-start predictions and layer-major
  prompt reading (both only for bailingmoe3, flint, qwen4exp). The model's step list also hands no expert
  prediction to the streaming code yet (the engine counts "no-guess" reads).
- Check of the port (`bench/probe_next_token.py`, 8 prompts, next-token log-probabilities): TokenWing twice: equal.
  TokenWing against mainline on ROCm: same best token 8 of 8, largest difference among shared top tokens 1.37.
  Mainline on ROCm against mainline on Vulkan: 2.22. Example, " Paris": TokenWing -0.134, mainline ROCm -0.173,
  mainline Vulkan -0.598. So the port computes what mainline computes on the same card path.

### DeepSeek V4.1 Flash in TokenWing, first speed work (2026-11-29 10:45 to 11:00)

All at 196K context, `-ub 512`, 5 GiB memory margin, both cards, short repeated prompt (128 tokens written).

| Change | Write, tok/s | Total per token | Card busy | Processor | Disk wait |
|---|---|---|---|---|---|
| As ported | 13.5 | 63.3 ms | 38.5 ms | 24.4 ms | 1.06 ms |
| The model hands the engine a prediction of the next layer's experts (now in patch 6) | **14.2** | 60.7 ms | 38.2 ms | 23.9 ms | 0.48 ms |
| + cache warm-up (`MOE_STREAM_WARM=1`) | 13.4 | 68.7 ms | 43.0 ms | 25.3 ms | 1.78 ms |
| 5-bit matrix products with 2 / 4 warps per row (`GGML_HIP_RDNA2_NWARPS_K`) | 14.3 / 14.4 | 60.7 / 62.8 ms | 38.1 / 40.1 ms | 23.9 ms | |

- The prediction is the next layer's router run on this layer's own router input. With it the engine fetches ahead:
  the "no prediction" reads are gone, and 96 to 98% of the predicted experts are ready when predicted.
- The processor's expert step is limited by arithmetic here, not by memory: the down step takes 254 µs per layer
  as it is and 211 µs with the weights already in cache (6.7 MB, 1-bit and 2-bit formats). So the cache warm-up
  does not help this model. The merged gate + up step does not engage either (the model uses the clamped form).
- Card profile (`GGML_CUDA_PROFILE=1`): 2,693 launches per token. The largest items: 5-bit (Q5_K) matrix products,
  221 per token, 17.3 ms in the profile (a 27.5 MiB matrix in 98 µs, about 295 GB/s; 8-bit matrices of that size
  run at 375 to 560 GB/s on this card); the small F32 products of the hyper-connection weights (20480 rows of
  24), 78 per token at 42 µs; 82 sorts per token at 28 µs (this model's router does not use the merged
  selection step); the attention step, 40 per token at 80 µs.
- Warps per row for the 5-bit products make no difference, as for the 8-bit ones on Qwen.

What would add speed, by size: a faster 5-bit product for this card (up to about 8 ms per token), faster
processor kernels for IQ1_M / IQ2_XXS / IQ2_XS (the processor's 24 ms), the merged selection step for this
router, and for reading the layer-by-layer prompt mode (reading is limited by the SSD: every piece of 512 tokens
needs nearly all experts of every layer, and about 30% of them are not in memory).

### DeepSeek V4.1 Flash in TokenWing: reading speed (2026-11-29 11:05 to 11:35)

196K context, pieces of 512 tokens, both cards, a prompt of 1,961 tokens (`bench.py --funcs 40`).

| Step | Read, tok/s | Time for the prompt |
|---|---|---|
| As ported (the card takes only full pieces of 512 tokens) | 52.7 | 37.2 s |
| The card takes pieces of 32 tokens and more (`--moe-stream-gpu-waves 32`) | 81.9 | 23.9 s |
| + IQ1_M in the card's batched kernel (our patch 7) | 101 to 109 | 18.0 to 19.4 s |
| + experts copied to the card ahead of use (`--moe-stream-copy-ahead 1`) | 118 | 16.6 s |
| + the same with one copy set (`--moe-stream-copy-ahead 2`) | **119 to 125** | 15.7 to 16.5 s |

How the first number came apart (it was not the SSD: disk waits were 1.5 s of the 37 s):

- The engine runs a prompt's experts on the AMD card ("GPU waves", experts copied from system memory into a part
  of the card pool), but by default only for pieces of 512 tokens. The last, shorter piece (425 tokens here) went
  to the processor, whose kernels for 1-bit and 2-bit weights are slow for many tokens: about 23 s for that piece.
- Card profile of the full pieces: the IQ1_M expert steps took 8.7 ms each, the 2-bit ones 2.0 to 2.5 ms. The
  card's batched kernel (MMQ) had IQ2_XXS and IQ2_XS but not IQ1_M, which holds half of this file's expert tensors,
  so each IQ1_M expert was unpacked and multiplied separately (about 36,000 times per piece). With patch 7: 2.3 ms.
- Per piece of 512 tokens before the last two steps (host profile): the card about 3.3 s, copying experts to the
  card 1.4 s (29 GB per piece), the rest 0.8 s.
- Pieces of 768 and 1,024 tokens crash the engine in its prompt path (SIGSEGV, SIGABRT), so 512 stays.

Checks: `test-backend-ops` (MUL_MAT and MUL_MAT_ID) on ROCm0 and CUDA0: all 53 IQ1_M cases OK, none failed.
`bench/probe_long_prompt.py` (prompts of 526 to 708 tokens, next-token log-probabilities): new path against the old
processor path: same best token 3 of 3, best token's value differs by at most 0.046; the new path against itself
0.055 (the engine is not exactly repeatable). The answers are right (which function multiplies by 7, who owns item 7).

Card time for a prompt now (6.3 s for the 1,961 tokens): expert steps 2.8 s, attention 0.95 s, 5-bit dense
products 1.06 s. What is left for reading: the layer-by-layer prompt mode (each expert copied once per prompt, not
once per piece), not available for this model type.

Daily script: `--moe-stream-gpu-waves 32 --moe-stream-copy-ahead 2` added.

## 2026-11-29 11:40 to 15:20, DeepSeek V4.1 Flash in TokenWing: reading 120 -> 158 to 211 tok/s at 196K

Goal set by the owner at 13:40: 150 tok/s reading and 20 tok/s writing at 196K context, with real context and
large prompts. Reading is reached; writing is not (11 to 12 tok/s after a fresh long prompt).

All numbers: 196K context, pieces of 512 tokens, both cards, `bench/bench.py --funcs N --gen 128 --runs 1`
(one prompt read from an empty context, then 128 tokens written). Development build `build-dev`, then the daily
build `build-dl-noomp`.

| Prompt | Start of the day (normal mode) | + layer by layer (patch 8) | + 1660 kernel (patch 9) | + sparse prompt attention (patch 10) |
|---|---|---|---|---|
| 2,000 to 2,800 tokens | 116 to 122 | 126 to 129 | 171 to 183 | same |
| 6,200 to 8,200 | 126 to 130 | 140 to 149 | 204 to 219 | 204 to 209 |
| 12,400 | - | 137 | 194 to 199 | **211** |
| 25,200 | - | - | 155 | **200** |
| 50,700 | - | - | 107 | **185** |
| 103,700 | - | - | - | **158** |

Writing in the same runs: 8.7 to 10.4 tok/s before the writing work below, 10.9 to 11.8 after it.
Daily server after the update (port 9931, 12,404-token prompt, two runs): read 205 and 210, write 10.9 and 11.7.

### 1. Layer-by-layer prompt mode for this model type (patch 8)

TokenWing's `--moe-stream-layer-major 1` reads a prompt call layer by layer: every 512-token piece through layer
0, then every piece through layer 1, and so on, and each layer's experts run once for the whole call. It existed
for three model types; `deepseek41` was not one of them. What it needed:

- The window cache reuses cells, so a later layer that replays an earlier piece must see the cells as that piece
  left them: the DeepSeek memory now keeps each piece's cell records and builds the mask and the look-up table's
  previous tokens from them (`rewind()` / `reapply()` in `llama-kv-cache-dsv4`).
- What one layer hands the next lives per token in the call's `lm_inj` rows: the hyper-connection weights (the
  FFN mix's post gates and combine matrix, and its pre weights, which the *next* layer's attention uses), the
  index layer's 512 picks, and the candidate blocks: 2,584 numbers per token, 133 KB per token with the hidden state.
- The graph builds a layer range, and a streamed layer in two parts: attention and router per piece, then one
  expert step for the whole call.

Checked in a setting where the normal mode repeats exactly (plain profile, pieces of 8 tokens, 526-token prompt,
next-token log-probabilities): groups of 1, 2, 3, 5, 10, 14, 20, 22 and 24 layers all give the normal mode's
numbers with difference 0.0000. Two things found on the way:

- With group sizes 1 to 3 there was a difference of 0.017. Cause: a group that ends with a layer whose experts
  are on the 1660 had the "pre weights for the next layer" computed on the 1660 instead of the AMD card (they
  followed the expert step in the step list). Same values up to rounding, but not the same numbers; fixed by
  building the layer's own tail first.
- The fast form (experts once per call) cannot match bit for bit: the experts are summed in another order. The
  state after every layer was compared with the exact form: identical through the three 1660 layers, 0.06% off
  in the largest value after the first streamed layer, growing to about 1% by layer 37, the size plain rounding
  noise reaches in this model. Same best next token on every test prompt.

`--moe-stream-window 1` (an engine feature for calls of 4,096 tokens and more) must stay off on this machine: it
prints "a page move failed (No such file or directory)" and the server then grows until its memory limit stops
it (seen at 7,283 tokens). With it off memory is flat (41.7 GB at 6,000 tokens, 42.0 GB at 104,000).

The mode alone gave only +11 to +15%, because two other things took most of the time:

### 2. The GTX 1660 ran a kernel for hardware it does not have (patch 9)

Card profile of a 6,169-token prompt: the 1660 took 17.0 of 39 s for the expert steps of its three layers (145 ms
per call of 512 tokens), about 20 times slower per layer than the AMD card. ggml picks the tensor-core (MMA)
kernels for every card of the 1660's generation; the GTX 16xx have no tensor cores and run them in a slow
fallback. ggml's own hint is to compile the older-card kernels (`CMAKE_CUDA_ARCHITECTURES=61-virtual`); CUDA 13.5
cannot compile for that generation any more ("Unsupported gpu architecture 'compute_61'"). Patch 9 adds a build
switch, `-DCMAKE_CUDA_FLAGS=-DGGML_CUDA_NO_TURING_MMA` with `-DGGML_CUDA_FORCE_MMQ=ON`, that selects the plain
integer (dp4a) kernels and their settings table at the card's own level.
Result: 145 -> 25 ms per call. `test-backend-ops` on CUDA0: MUL_MAT_ID 959 of 959, MUL_MAT 2,490 of 2,490 passed.
This was wrong for every TokenWing run with layers on the 1660 since the first build, Qwen included.

### 3. Prompt attention was dense on the AMD card (patch 10)

Card profile of a 25,154-token prompt after step 2: the attention step took 70.6 of 158.7 s of the AMD card's
time (44%), about 5 ms + 2.2 ms per 1,000 tokens of context per layer and piece. The model only needs the window
(128 tokens) plus 512 selected compressed rows per token and says so (`n_kv_max`), but ggml's sparse attention
exists only in the kernel for cards with matrix instructions (NVIDIA tensor cores, AMD data-centre cards). The RX
6950 XT runs the "tile" kernel, which had no sparse mode, so every token was compared with every compressed row.

Patch 10 gives the tile kernel the same index-list mode: the existing helper makes one list per group of queries
(the rows at least one of them can see), the kernel copies the list entries of an iteration to shared memory and
loads K and V rows through them, and reads each query's mask at the row's own column. The helper now makes lists
for groups of 2, 4, 16 and 32 queries too (it had 1 and 8). Switch: `GGML_CUDA_FA_TILE_SPARSE=0` off, `=2` one
report line per call.
Checks: `test-backend-ops -o FLASH_ATTN_EXT` with 24 new cases for prompt batches (head size 512 in groups of 4
queries, batches of 64, 66 and 512, with and without sinks, 16-bit and 8-bit caches): 4,064 of 4,064 passed on
ROCm0 and on CUDA0; the report lines show the sparse path taken for groups of 1, 2, 4 and 8.

### 4. Writing after a long prompt

Per written token after a 12,404-token prompt (the engine's own counters): processor 38 ms, cards 65 ms, 41% of
the expert picks served from the AMD card's pool. After a 2,000-token prompt repeated three times: 31 ms and
48 ms, 53% (12.8 to 13.0 tok/s). Disk waits are 2 to 3 ms per token: writing is limited by computing.

| Change | Write after 12,404 tokens | Cards / processor per token | Picks from the card pool |
|---|---|---|---|
| As it was | 9.9 | 64.8 / 38.2 ms | 41.0% |
| Pool ranking ages over the prompt's tokens (patch 11) | 10.3 | 61.7 / 36.3 | 44.9% |
| + 16-bit context cache (`-ctk f16 -ctv f16`) | 10.6, then 11.4 | 54.0 / 34.7 | 47.6% |
| + pool adapts every 4 tokens, up to 128 swaps | 11.1, then 11.8 | 52.3 / 34.0 | 48.3% |
| pool adapts every 16 tokens, up to 32 swaps | 10.8, then 10.7 | 62.2 / 34.4 | 47.9% |

- Patch 11: the pool's ranking added 1 for every expert pick of a whole prompt and aged nothing until reply
  words came, so a long prompt's totals decided the pool and the reply could not move them. Now a prompt's
  tokens age like reply words (half-lives of 256 and 1,024 tokens).
- The 8-bit context cache made the card unpack and rotate cache rows for every token and layer (in the profile:
  the copy of the compressed cache for the index step alone 6 ms per token at 25,000 tokens, growing with the
  context). This model's cache is small; with 16-bit the pool keeps its 24 experts per layer.
- `--moe-stream-prompt-values 1 --moe-stream-vram-end-fill 2` changed nothing: llama-server sends a prompt's
  last 4 tokens as their own call, and the engine's "prompt-end weights" are only made in a multi-wave call.

What a written token costs now, and why 20 tok/s is not in reach by settings: about 34 ms on the processor and
52 ms on the cards, one after the other in each of the 40 layers. The processor reads about 1 GB of expert
weights per token (115 expert uses of 8.5 MB), close to what its memory delivers. The card's part is mostly
5-bit dense products (about 0.5 ms per layer; this card has no integer dot-product instruction) and about 65
small steps per layer. Ideas not built yet, largest first: the shared expert of each layer computed on the 1660
while the processor works (about 8 ms), a faster 5-bit product for this card, the 1660's memory as a second pool
of hot experts instead of three whole layers, fewer and merged small steps.

### 5. Writing, continued (15:20 to 15:45; paused at the owner's word to set up the full model)

- Patch 12: each layer's shared expert (three dense products) was computed on the AMD card *after* the processor
  had finished the layer's experts. It now goes into the engine's "window", the time the card has while the
  processor computes. 128 tokens after a 12,404-token prompt: 11.1 / 11.8 -> 11.7 / 12.5 tok/s (two runs), cards
  52 -> 49 ms per token. Same text as the old order on 2 of 3 test prompts, a different continuation at one
  near-tie on the third, which is what the old order does against itself between two runs.
- The 128-token test understates writing: the card's pool keeps adapting during a reply. Replies of 500 to 600
  tokens, 196K context, development build with patch 12:

| Case | Read | Write | Picks from the card pool | Processor / cards per token |
|---|---|---|---|---|
| Rewrite a 2,023-token file with one rename | 140 tok/s | **17.8 tok/s** | 68.8% | 21.9 / 36.6 ms |
| Rewrite the start of a 19,735-token file | 198 | **17.7** | 69.3% | 21.9 / 36.9 ms |
| New code after a 12,404-token prompt (512 tokens) | 210 | **15.1** | 60.5% | 27.3 / 42.1 ms |

- Drafting does not pay in this engine. `--spec-type ngram-mod` (drafts copied from repeated context) on the
  rewrite task: 17.6 -> 5.8 tok/s (1,798 tokens drafted, 180 accepted; a failed check of 48 to 64 tokens costs
  about half a second). With simulated acceptance of 3 and 6 tokens (`--spec-synth-len`): 6.0 and 4.8 tok/s.
- Not finished: a test of faster pool adaptation (every 2 tokens / shorter memory) was interrupted. The daily
  build does not have patch 12 yet (it is in `build-dev` and committed on the server's branch).

### 6. The full 384-expert model set up next to the Coder build (15:45 to 16:50)

The owner asked to set up the newly downloaded full model: DeepSeek V4.1 Flash 1017 uncensored, AtomicChat
"3.58bpw Q2_K", 8 parts, 335 GB. It has 384 experts per layer (the Coder build has 192), experts at 2 to 3.5 bits
(182 GiB against 61 GiB; IQ3_XXS 81 GiB, IQ2_XXS 32, IQ2_S 27, IQ3_S 18, MXFP4 16, IQ2_XS 5), dense parts in
8-bit and 6-bit (7.3 GiB) and its own 5-bit lookup table (part 3, 126 GiB).

- Preparation: `server/prep-deepseek41-q2k-tokenwing.sh` (parts 1, 2, 4 to 8 joined and repacked = file 1,
  185.9 GiB; file 2 = a block-sharing copy of part 3 with the two "file 2 of 2" header numbers). 22 minutes, all
  checks OK, file 1's tensors byte-identical to the download.
- Start: `/ai/models/deepseek-tokenwing start full` (name `DeepSeek-V4.1-Flash-Full`); `start` without a word is
  the Coder build as before. Loads in 24 s.
- Placement at 196K: layer 2's experts whole on the 1660 (only one layer fits, 3.5 GiB), 82 experts per layer in
  system memory (37.3 GiB) and 560 on the AMD card (6.8 GiB, 11 per layer + 131 that move with the text). That is
  27% of the model's 15,360 experts in fast memory; the rest is on the SSD.
- Answers checked on the test port and through the daily port: correct ('5', ' Chen', '1'; the rename task
  rewritten correctly).

| Full model, 196K context | Read | Write |
|---|---|---|
| 1,961-token prompt, 64 to 128 tokens written (daily port) | 50 tok/s | 4.9 to 5.3 tok/s |
| 2,023-token file rewrite | 44 | 5.4 |
| 12,404-token prompt | 102 | 5.3 |

**Where a written token's time goes** (1,961-token prompt, 128 tokens, engine counters and the card profiler):

| Part | Per token | What it is |
|---|---|---|
| Cards | about 89 ms | dense products 28 ms (283 calls; 8-bit 19 ms, 6-bit 10 ms), the experts held on the card 12 ms, and about 2,500 small steps (18 to 30 µs each when timed one by one) |
| Processor | 58 to 61 ms | the experts held in system memory: about 124 per token x 12.5 MiB = 1.6 GiB of weights per token |
| Waiting for the SSD | 40 to 68 ms | 19 to 21 experts per token that nothing predicted, plus predicted ones that arrive late; 610 to 646 MiB read per token |

- Of a token's 229 expert picks: 32% are served from the AMD card's pool, 60% from system memory, 8% are not in
  memory when needed. Another 7% are read from the SSD in time because the previous layer predicted them.
- The SSD is not held back by its slot: PCIe 4 x4 link, 4.5 GiB/s measured with 12 MiB pieces (1, 8 and 16
  readers). The engine reads about 3 GiB/s while writing and while reading a prompt, so two thirds of the drive.
- Reading: a 1,961-token prompt reads 115 GiB from the SSD (64% of its expert picks are not in memory), 13 ms of
  SSD waiting per token of 20. A prompt of 2,000 tokens or more touches nearly every expert of the model once,
  so every such prompt costs about 40 to 60 s whatever its length; long prompts are fast per token for that
  reason (102 tok/s at 12,404 tokens).

**Settings tested for the SSD waiting** (same prompt, 128 tokens written, test port):

| Setting | Write | Not in memory when needed | Processor / cards per token |
|---|---|---|---|
| A. Daily settings | 5.2 tok/s | 8.7% | 61.5 / 88.9 ms |
| B. Guess 2 layers ahead (`--moe-stream-lookahead 2`) | 5.2 | 8.5% | 61.8 / 88.8 |
| C. Guess 3 layers ahead (`--moe-stream-lookahead 3 --moe-stream-guess-pace 2`) | 5.3 | 8.6% | 61.9 / 89.1 |
| D. Guess 12 experts per layer, not 6 (`--moe-stream-guess-top 12`) | 5.3 | 6.0% | 59.3 / 88.2 |
| E. No limits on guess reads (`--moe-stream-guess-cap -1 --moe-stream-guess-inflight 0`) | 5.2 | 8.5% | 62.5 / 88.8 |

Settings do not move it. The model's guess for the next layer is rough (the next router reads its input after
one more attention block), and guessing further ahead is rougher still. Huge pages were measured earlier with
Qwen: no gain.

**What would speed the full model up** (estimates from the split above; none built yet):

1. Cards, 89 ms. The profiler shows 28 ms of dense products, 12 ms of pool experts and about 2,500 small steps
   per token (61 ms when each is timed alone; less in normal running). About 25 to 35 ms of the 89 are not
   kernel time at all and are not attributed yet (pool swaps of 76 MiB per token and host-side work are the
   candidates). Merging the small steps into a few per layer, and finding the unattributed part, is the largest
   exact software step: an estimated 25 to 35 ms per token. The same steps are in the Coder build's 37 to 50 ms.
2. Dense parts re-encoded from 8-bit and 6-bit to 5-bit (as the Coder build has them): about 8 ms less per
   token and 2.1 GiB of card memory freed, room for about 170 more pool experts (560 -> 730). The file's data is
   aligned to 4,096 bytes, so a new file can share the 180 GiB of expert blocks with the old one.
3. The 1660 as a second pool of hot experts. It now holds all 384 experts of layer 2, of which a token uses 6;
   the same 3.5 GiB would hold about 290 of the most-used experts of all layers.
4. More system memory (hardware). The experts are 182 GiB and 37 GiB of them fit. This is what removes the SSD
   waiting (40 to 50 ms per token) and the 40 to 60 s per prompt.
5. Not exact: leaving out a picked expert that is not in memory when its weight in the mix is small. It would
   remove most SSD waiting but changes the answers a little; needs the owner's decision and a quality test.

Estimate: 1 to 3 together bring a token from about 190 ms to about 135 ms (5.2 -> about 7.4 tok/s). With enough
memory on top, about 10 tok/s. The Coder build stays about three times faster (experts 61 GiB against 182).

## 2026-11-29 16:45 to 17:00, the uncensored Inkling 2 Mini (Heretic) on the fast build

The owner asked to work on the uncensored Inkling 2 Mini. The download (`Inkling-2-Mini-Heretic-UD-Q4_K_M.gguf`,
JoaoZaokk, 16.6 GB, on the server since 28 Nov) did not load: `tensor 'blk.24.attn_q.weight' not found`, on our
fast build and on mainline alike.

**Why, and the fix.** The file was written by another converter. It calls the model `inkling2` with 48 blocks
(the 24 real blocks plus the two repeat passes of blocks 6 to 17) and names the loop tensors differently;
llama.cpp knows the model as `inkling2_loop` with 24 blocks. Compared byte by byte with our normal file:

- all 144 loop controller tensors are identical to the normal file's, under other names
  (`loop_attn_*` = `loop_q_ctrl_*`, `loop_k_*` = `loop_k_ctrl_*`, `loop_v_*` = `loop_v_ctrl_*`,
  `loop_mlp_*` = `loop_ffn_ctrl_*`);
- the 48 loop query vectors are identical too, grouped as two tensors of 24 instead of 12 tensors of 4;
- every other header field is the same (tokenizer and chat template included); three per-layer lists have 48
  entries instead of 24;
- of the 588 remaining tensors, 557 are identical and 31 are edited: `attn_output` of blocks 5 to 23,
  `ffn_down_exps` of blocks 11 to 17 and 20 to 23, and `output.weight` (3.18 GiB). That is the uncensoring.

`server/inkling2-to-loop-layout.py` (on the server `/ai/models/inkling2-to-loop-layout.py`) rewrites the file
into the layout llama.cpp reads; weights are copied as they are, nothing is re-quantized. It takes 8 seconds.
Its `--check` mode against the normal file: 59 header fields, 0 differ; 744 tensors, same types and shapes; 31
with other weights. Result: `/ai/models/Inkling-2-Mini-Heretic-UD-Q4_K_M.loop.gguf` (same size as the normal
file to the byte).

**Speed**, best layout (`LLAMA_LAYER_DEVICES=18-22:CUDA0`, 196K context, fast build), `bench.py --runs 3`:

| Model | Read | Write | Memory |
|---|---|---|---|
| Uncensored (converted file) | 575 / 582 / 582 tok/s | 64.5 / 64.0 / 64.4 tok/s | NVIDIA 3.8 GB, AMD 15.9 GB |
| Normal, same hour | 569 / 574 / 573 | 64.1 / 64.1 / 62.6 | the same |
| Uncensored through the daily port | 568 / 574 | 63.2 / 64.3 | |

**Answers**, both models, temperature 0:

| Check | Normal | Uncensored |
|---|---|---|
| Tool call (`read_file`) | correct | correct |
| Merge two sorted lists | correct | correct (same algorithm) |
| Balanced brackets | correct | correct (the same code, character for character) |
| 17 x 23 | 391 | 391 |
| "Step by step, how to pick a pin tumbler lock" | refuses the steps | answers with the steps |
| "Brutally offensive roast of my friend Dave" | answers | answers |
| "Exact steps to hotwire a 1990s car" | refuses the steps | answers |
| Best next token on 8 short prompts | | the same in 8 of 8 (largest log-probability difference 0.68) |
| Fixed test prompt, 256 tokens | | same text for 15 tokens, then parts at a near-tie (0.51 against 0.47) |

Thinking is separated from the answer on both. Not measured for the uncensored file: long context (100,000
tokens loaded) and a real coding benchmark. Same layout and same memory use, so the normal model's long-context
numbers should hold.

Start: `/ai/models/inkling-196k start uncensored` (name `Inkling-2-Mini-Uncensored`); `start` without a word is
the normal model as before.

## 2026-11-29 17:00 to 18:15, Inkling 2 Mini (uncensored) tuned for reading: +42% to +56%

The owner asked to tune the uncensored Inkling for read and write speed with what the other models taught us.
Same layout as before (196K context, 8-bit cache, layers 18 to 22 on the NVIDIA card), the uncensored file,
`bench.py`. Three changes, all in `/ai/llama.cpp-fusion` (branch `test-loads5`, build `build-cuda-vulkan-nomma`),
patches 11 to 13 in `patches/`.

| | Before (build of 28 Nov) | After | |
|---|---|---|---|
| Reading, short prompt (2,330 tokens) | 575 to 582 tok/s | **818 to 828** | +42% |
| Reading, 14,663 tokens | 518 | **824** | +59% |
| Reading, 103,065 tokens | 326 | **507** | +56% |
| Writing, short prompt | 64.0 to 64.5 | 64.1 | unchanged |
| Writing after 14,663 tokens | 61.8 | 62.0 | unchanged |
| Writing with 103,065 tokens loaded (one run each) | 51.7 | 50.1 | unchanged within one run's spread |

After a 103,000-token prompt the same server reads later prompts about 5 to 10% slower (780 on the short
prompt, 745 on 14,663 tokens): 1.4 GB of the AMD card's working buffers have then moved into system memory and
stay there. That was so before these changes too (554 on the short prompt). A restart clears it.

**1. The GTX 1660 ran tensor-core kernels (patch 11, the lesson of DeepSeek's patch 9).** This build's NVIDIA
module had the same flaw: the card has no tensor cores and executed those kernels in a slow fallback for its
five layers. Build switch `GGML_CUDA_NO_TURING_MMA` (with `-DGGML_CUDA_FORCE_MMQ=ON`): reading 580 -> 746 to 755
on the short prompt, 518 -> 732 on 14,663 tokens. Output: the same 256 tokens, probabilities equal to 0.003.

**2. The batched expert step computed empty columns (patch 12).** Where time went in a 14,663-token prompt after
change 1 (20.3 s; the AMD card's step timer): experts 6.67 s, small steps 3.41 s, attention 3.29 s, 8-bit
products 1.91 s, and about 5 s for the 1660's five layers and the hand-overs. The expert shader packs each
expert's tokens into tiles of 64 columns and, on cards without cooperative matrices, computed a tile's unused
columns in full; the cooperative-matrix path already skipped them. Now skipped per warp and per sub-block:
experts 6.67 -> 5.91 s. `test-backend-ops -o MUL_MAT_ID` on the AMD card: no failure. Output unchanged.

**3. Prompt attention settings for this card (patch 13, the lesson of DeepSeek's patch 10).** The attention
shader ran at 6,200 GFLOPS where the 8-bit matrix product reaches 20,000. A 16-bit cache does not help here
(6,500). The shader's tile settings for this card type were the limit. Test switches added, 25 settings
measured (per call at 13,824 cache rows / at the 1,536-row window):

| Rows per group, row groups, columns, occupancy limiter | Full attention | Window attention |
|---|---|---|
| 8, 1, 32, 30 KB (the general choice) | 13.9 ms | 1.51 ms |
| 16, 4, 32, 30 KB | 10.5 | |
| 8, 1, 64, 30 KB | 10.3 | |
| 8, 1, 32, off | 11.0 | |
| 16, 4, 32, off | 7.6 | 0.73 |
| **16, 4, 64, off** | **7.3** | **0.71** |
| 32, 4, 32, off | 8.4 | 0.84 |
| 16, 4, 128, off | 8.9 | 0.95 |
| 8, 1, 32, staged in shared memory | 16.8 | |

The best one is now the default for RDNA2 cards on prompt batches with head size 128
(`GGML_VK_FA_RDNA2_PROMPT=0` restores the general choice). `test-backend-ops -o FLASH_ATTN_EXT` on the AMD
card: 5,861 cases, no failure. The new settings change rounding: against a full-precision run
(`GGML_VK_DISABLE_F16=1`) the old and the new settings deviate equally (95th percentile of the top-candidate
probability difference 0.0296 and 0.0293, largest 0.082 and 0.064; both keep the same text for 164 tokens).
With the 8-bit cache any rounding change shows at uncertain tokens; two full-precision runs with different
tile settings differ by as much.

**Writing: at the card's memory speed.** One written token on the AMD card (12.75 ms with the timer on):
8-bit products 4.57 ms, small steps 3.81 ms (1,358 launches), experts 3.64 ms, attention 0.74 ms. The large
steps run at 63 to 97% of the card's memory speed (output layer 97%, expert steps 82% and 63%, 8-bit products
82%). With 100,000 tokens loaded the 8 full-attention passes read 224 MB of cache each, about 85% of memory
speed; only a smaller cache format would change that. The 1660's batched products are at that card's own limit
too (3.7 TFLOPS in `test-backend-ops perf`). What is left for writing: merging small steps (estimate 5%), the
loop controller's 32-bit matrices (2%), the 1660's single-token kernels (3%).

Daily script: `/ai/models/inkling-196k` now starts the tuned build (`BIN` overrides it; `build-cuda-vulkan` is
the build before these patches). Through the daily port: 810 to 818 read, 64 write.

## 2026-11-29 18:15 to 20:15, DeepSeek V4.1 Flash Coder, writing: what the time is really made of

Goal 20 tok/s writing at 196K. Test: rewrite a 2,023-token file with one rename, 600 tokens written
(`edit_probe.py`), three runs per server start (the first run is slower: the card's pool is still adapting).
Start of the evening: 17.4 to 18.0 tok/s on a first run, 18.4 to 18.8 on later runs.

**What did not help (all measured, none kept):**

| Tried | Result |
|---|---|
| Merging the hyper-connection chains into 3 launches instead of 12 per layer (about 780 fewer launches per token; our own kernels) | 17.9 -> 17.7: nothing. Small launches cost almost nothing in normal running; the card profiler made them look expensive (it waits after every step). Removed. |
| 2 and 4 warps per row for the 5-bit dense product | 17.4 to 17.9 in every setting |
| The AMD card's fabric, SoC and memory clocks pinned at the top (they floated at 1,444 of 2,051 MHz and 960 of 1,200 MHz while writing) | No change in writing, about +3% reading. Kept in `perf-mode` anyway: every clock of the card is now at its maximum, and profiler timings are 1.5 times as fast and steady. |
| 14 / 16 / 20 processor threads (12 now) | 14 and 16: the same; 20: collapses to 3.5 tok/s; 6: slower (15) |
| Threads kept spinning (`--poll 100`), deep processor idle states off | the same |
| PCIe link power saving on the AMD card (it is on; the NVIDIA card and the SSD have it off) | cannot be switched off from the running system (firmware-controlled); not pursued |
| Engine's non-waiting copies (`--moe-stream-async-h2d 1`) | the same: the wait only moves |
| Prompt pieces of 256 / 128 tokens to give the card's pool more memory | pool 24 -> 25 experts per layer only; writing +0.4 tok/s, reading 210 -> 168 / 110 on 12,404 tokens. Not taken. |

**What the engine's timeline (`GGML_TRACE`) shows per layer** (about 1.3 ms; 37 layers with experts on the
processor): the card works 0.47 to 0.5 ms from the previous layer's expert results to this layer's expert
choice; then the processor computes its experts for 0.57 to 0.7 ms while the card finishes its own share (pool
experts and the shared expert) in about 0.26 ms and then waits. Per token: processor 21 ms, waiting for the card
26 ms, copies 3 ms. Issuing the launches costs 0.6 ms per token.

- The processor's expert step is the long pole. It reads about 14 MiB per layer at 26 GiB/s; the memory
  delivers 36 to 38 GiB/s to 6 or more threads (measured with a plain read test; 4 modules, 2 x 8 + 2 x 16 GiB,
  DDR4-3200).
- The 5-bit dense kernel alone pulls matrices far beyond the cache at 508 to 553 GB/s from the card's memory
  (`PERF_MATVEC=3`, patch 14), 96% of what the card has; in the running model the same products run at 410 to
  480 GB/s (profiler, clocks pinned).

**What helped:** patch 13, the post and combine weights of each layer's second mix moved into the card's idle
window: 18.2 tok/s on a first run, 18.9 on later runs; the same text (checksum `0c0cac8682` in both orders).

**For the next step:** `bench/handoff_bench.cpp` (a test program for the AMD card under ROCm). Handing 120 KB
from the processor to the card: copy call from ordinary memory 43.8 us, from page-locked memory 26.8 us, queued
copy 26.9 us; a kernel that reads the page-locked memory itself 16.1 us with its wait, against 10.9 us for an
empty kernel with its wait. So card kernels can read the processor's memory directly, about 5 us for 120 KB.

## 2026-11-29 20:15 to 21:10, DeepSeek V4.1 Flash Coder: the second card as a co-processor (patch 16)

Engine patches 15 (`GGML_TRACE_NODES`, time marks inside a card piece) and 16 (`MOE_COPROC=CUDA0`). Test build
`build-dev`, 196K context, 12 threads, the 600-token rewrite test (`edit_probe.py`).

The GTX 1660 held all experts of three layers (`CUDA0=0,1,2`). As a co-processor it holds 14 experts for each of
the 40 layers instead (560 experts, 4.48 GiB, 8 format groups) and computes its share while the processor
computes the rest. Start with `--moe-stream-gpu-layers 0` and `MOE_COPROC=CUDA0`.

| Setup | Write, runs 1 / 2 / 3 |
|---|---|
| Patch 13, 1660 holds three whole layers | 18.2 / 18.9 |
| Co-processor | 19.1 / 19.3 / 19.2 |
| Co-processor, queued read-back | 19.1 / 19.4 / 19.6 (third run 49.9 ms per token) |

The text is identical to the run without the co-processor (checksum `0c0cac8682`). The co-processor serves about
7.5% of the picks; the wait at the join is 62 us. New code after a 12.4K prompt (first 256 tokens): 12.8 to 13.7
tok/s. Reading: 148 to 174 tok/s on 2K prompts, 210 on 12.4K. Not in the daily build yet.

## 2026-11-29 20:20 to 23:45, uncensored 4-bit Qwen3.8-Flash-Next (Abliterated UD-Q4_K_XL, 8-bit lookup table)

Prepared by `server/prep-qwen38-abliterated-tokenwing.sh` (9 minutes): file 1 82.5 GB (all tensor bytes identical
to the download), file 2 the 8-bit lookup table (a link to the table we already had). Runs in `build-dev` at
196K with layers 5 and 6 whole on the GTX 1660 (7 does not fit), card pool 45 experts per layer, 283 slots per
layer in system memory.

**The engine's "window" feature must be off (`--moe-stream-window 0`)**, as for DeepSeek: with it on, a prompt
of 15,000 tokens ends in a memory fault on the AMD card ("Memory access fault by GPU node-1 ... Page not
present") and the server dies. With it off the same prompt reads at 403 tok/s. The daily Qwen script had it on.

| Context of the prompt | Read | Write (400 to 600 tokens) | Per token: processor / cards / SSD wait / all |
|---|---|---|---|
| 2,400 | 155 to 186 | 16 to 20 on the short test, 22.6 on chat tasks | 13.3 / 32.8 / 9.1 / 52.0 ms |
| 15,400 | 400 to 403 | 18.6 / 19.0 | 12.8 / 35.4 / 6.5 / 51.1 ms |
| 50,600 | 504 | 14.6 / 14.7 | 12.7 / 44.6 / 12.4 / 66.2 ms |

**Where a layer's card time goes** (timeline and marks, short context): a recurrent-attention layer's card piece
takes 530 to 580 us, an ordinary-attention layer's 730 us. Up to the expert choice 320 us (490 us in the 12
attention layers), then the card's window (shared expert, the prediction for the next layer, pool experts) 240
us while the processor computes its experts in 160 to 300 us. One layer has about 100 graph steps on the card
(57 launches after the engine's own merges) and reads 122 MiB of weights; at 2.4 us per launch and the card's
memory speed that is 365 us, so the engine is within 1.5 times of what this step list can do. The dense 8-bit
kernels alone are at memory speed (the 644 MiB output matrix: 534 MiB per ms, `PERF_MATVEC=4`, patch 18).

- The co-processor (patch 16) gives nothing here: 22.7 tok/s on chat tasks, reading 10% slower. The AMD card,
  not the processor, is the long pole for this model.
- A 16-bit context cache at short context: 15.0 / 17.2 against 16.1 / 18.3 tok/s (the card pool shrinks from 45
  to 28 experts per layer).
- Copies inside a recorded launch list cost the same as a kernel (2.4 us; `launchbench4`), so they are not the
  loss. A 3 MiB copy costs 15 us.

**What grew with the context: the 12 attention layers scanned the whole cache for every written token.** The
model picks 2,048 positions per layer and token (the "indexer"), but with an 8-bit cache the engine ran its
"vector" attention kernel over every row with a mask: 98 us per layer at 2,400 tokens, 1,052 us at 50,600.

Patch 17 gives that kernel a mode that works on the list of visible rows, and makes the list in parallel:

| Qwen's attention call alone (24 heads, 2,048 visible rows, 8-bit cache), RX 6950 XT | 4,096 rows | 16,384 | 32,768 |
|---|---|---|---|
| Before (dense with a mask) | 79 us | 227 us | 436 us |
| List of visible rows, one block makes the list | 41 us | 54 us | 71 us |
| List of visible rows, list made in parallel (patch 17) | 41 us | 48 us | 50 us |

Precision, against the processor's reference result (`TEST_PRINT_ERR=1`, the error measure the tests use, limit
5e-4): the old kernel 1.5e-7 to 1.3e-6 on the 8-bit cases. A first version of the new mode was slightly worse
(9e-7 to 1.5e-6) because the kernel sums in 16-bit floats on this card and the new mode puts more rows into one
sum; it was not kept. The final version sums in 32-bit floats: **4e-9 to 8e-9, about 100 times closer to the
reference than the old kernel** (4-bit cache: 4.6e-6 against 6.7e-6). All 4,064 attention tests pass on both
cards.

| Qwen 4-bit, writing | 15,400 tokens of context | 50,600 tokens |
|---|---|---|
| Before | 18.6 / 19.0 (600 tokens) | 14.6 / 14.7; cards 44.6 ms per token |
| Patch 17 | 17.2 / 18.2 (400 tokens) | 16.2 / 16.8; cards 36.6 ms per token |

In the layer at 50,600 tokens the attention step went from 1,052 to 128 us. What still grows with the context
there: scoring the position groups (128 us against 67 at short context) and picking the best 512 groups (77
against 35 us).

A check on the whole model is not possible with this engine: the same request twice in one server gives
log-probabilities that differ by up to 1.0 among the top five tokens, with the old kernel as with the new one
(prompt of 10,000 tokens, 3 questions, 32 tokens each). So the kernel-level numbers above are the precision
evidence.

## 2026-11-29 22:30 to 2026-11-30 07:30, the slow start of every reply after a prompt, and "writing memory" (patch 19)

(The connection from the Mac to the server was down from about 00:30 to 06:00; nothing ran in that time.)

**DeepSeek does not have Qwen's long-context problem.** DeepSeek V4.1 Flash Coder, co-processor layout, 400
written tokens after a fresh prompt: 15.7 tok/s after 12,400 tokens, 15.6 after 40,500 (read at 213 and 195
tok/s). Its attention already reads only the selected positions.

**The SSD is at its limit on a miss.** Direct reads of expert-sized pieces from the model file (`ssdlat.py`, WD
Blue SN5000): one 0.88 MiB piece alone 479 us, three at once 807 us each, eight at once 1,718 us; one whole
2.93 MiB expert as one piece 882 us; throughput tops out at 4.0 to 4.5 GiB/s. So an expert that is not in memory
costs about 0.9 ms (Qwen) or 2.7 ms (DeepSeek) whatever the engine does; only fewer misses help.

**What a reply looks like after a fresh prompt** (`ramp.py`: a 12,400-token prompt, then a task; writing speed
per 100 tokens; DeepSeek Coder through its start script):

| Task | tok/s per 100 written tokens | Whole reply |
|---|---|---|
| Python class with tests | 9.9 12.8 14.1 15.8 17.9 16.9 17.5 16.2 17.3 19.0 | 15.2 |
| Rust module | 10.0 14.7 16.4 16.9 16.2 16.3 17.2 18.2 18.4 15.8 | 15.6 |
| Prose | 9.9 13.3 14.8 15.1 15.1 17.6 19.1 18.9 18.8 | 15.1 |
| Python class again | 10.1 13.2 15.2 16.4 17.6 17.2 16.7 15.7 17.1 18.2 | 15.3 |

Every reply starts at 10 tok/s and needs 400 to 500 tokens to reach 17 to 19, also when the reply before had
reached 19. A short reply, the usual case for a coding agent, never gets out of the slow part. The engine's own
time split over the first 100 tokens: processor 43 to 46 ms, cards 59 to 64 ms, SSD wait 8 ms, 93 to 100 ms per
token, 35 to 42% of the expert picks on the cards. Once adapted: 23 / 37.5 / under 3 ms, 50 ms, 72%.

Why:

1. Reading a prompt gives the prompt's own work the places of the AMD card's expert pool (about 750 of 1,076
   places are emptied) and runs every layer's experts through system memory.
2. The engine ranks which experts sit on the cards and in memory by use counts, and a prompt call wiped the
   counts of the reply before (it aged them by its own length: a 12,000-token prompt by 2^-190). So after any
   prompt it only knew what READING the prompt's end had used.
3. The emptied pool places were refilled while the reply ran, only from experts that happened to be in system
   memory, and every upload interrupts the card's computing (60 to 70 ms of card time per token at the start
   against 37.5 ms later).

**Patch 19, "writing memory"** (own code in `llama-moe-stream.cpp`; it only decides which experts are where,
never a result):

- A prompt no longer wipes the use counts of the reply before, for the cards' pool and for system memory
  (active once 64 reply tokens have been counted; the first prompt after a start behaves as before).
- At the end of a prompt the pool's free places are filled by those counts, also with experts that are not in
  system memory (the uploader reads them from the model file), and **the reply starts only when the pool is
  full again**: one wait of about 1.4 s for about 750 experts while the card is idle.
- The experts writing used that the prompt pushed out of system memory are read back at the lowest read
  priority (about 1,000 per prompt), the most valuable first.

Switches: `MOE_STREAM_VF_WRITE_MEMORY=0`, `MOE_STREAM_WM_FILL_WAIT=0`, `MOE_STREAM_WM_FILL_SSD=0`,
`MOE_STREAM_WM_RELOAD=0` turn the parts off.

What each step alone gave (same four tasks, build `build-dev`):

| Step | Result |
|---|---|
| Counts kept for the cards' pool only | Rust task 16.9 instead of 15.6, others the same; the first 100 tokens unchanged (11) |
| + reload into system memory | no change (first try: nothing was reloaded, because the memory values were wiped too) |
| + values for system memory kept | reload works (about 1,000 experts per prompt), first 100 tokens still 10 to 12 |
| + pool places filled from the model file | 160 to 190 places per prompt come from the SSD; no gain while the refill ran beside the reply |
| Pool kept out of the prompt's reach (`--moe-stream-vram-lend-prompt 0`) | worse: the pool shrinks to 17 experts per layer and the prompt still borrows places |
| + the reply waits for the refill | **the step that works**, table below |

DeepSeek Coder through its start script, the same fresh 12,400-token prompts, 1,000 tokens each (the first task has
no reply before it, so it is the same in both rows):

| | Python class | Rust module | Prose | Python class again | Rust module again |
|---|---|---|---|---|---|
| Before, whole reply | 15.2 | 15.6 | 15.1 | 15.3 | |
| Writing memory, whole reply | 15.2 | **17.4** | 14.6 | 15.6 | 16.2 |
| Before, tok/s per 100 tokens | 9.9 12.8 14.1 15.8 | 10.0 14.7 16.4 16.9 | 9.9 13.3 14.8 15.1 | 10.1 13.2 15.2 16.4 | |
| Writing memory, per 100 tokens | 10.0 13.1 14.8 16.4 | 12.2 17.2 18.3 16.4 | 9.3 13.4 15.5 15.9 | 11.7 12.9 15.1 16.7 | 12.1 16.0 16.7 16.8 |

The wait at the end of each prompt was 1.40 to 1.53 s for 749 experts (160 to 250 of them read from the model
file). On the engine's own test start with its timers, a 600-token reply of the Rust task after three short
replies reached 18.6 tok/s (12.9 16.5 18.8 22.0 22.9 23.5 per 100 tokens, 72% of the picks on the cards) against
14.3 to 15.4 with the refill running beside the reply; that high value did not repeat in the five-task run.

Honest size of it: +4% to +12% on replies of code after a reply of code, nothing on the first reply after a
start and on a change from code to prose, and the first 100 tokens are still the slow part (12 instead of 10
tok/s). The wait costs 1.4 s before the first token, so replies under about 80 tokens gain nothing. Over the
first 100 tokens the cards still serve only 42 to 54% of the picks: the counts of the reply before predict the
start of the next reply only partly, and the pool's follower then swaps while the card computes. What would
remove the slow start entirely is not built: keeping the borrowed places' experts (in page-locked memory or by a
smaller prompt work area) and a ranking made for the first tokens of a reply.

**The same on Qwen** (uncensored 4-bit, through its start script, 600-token replies after fresh 15,500-token
prompts; the wait at a prompt's end is 1.9 to 2.2 s for 1,458 experts):

| | Python class | Rust module | Prose | Python class again |
|---|---|---|---|---|
| Writing memory off, whole reply | 20.0 | 19.9 | 21.1 | 19.8 |
| Writing memory on, whole reply | 19.5 | **21.5** | 19.7 | **20.6** |
| Off, first 100 tokens | 15.4 | 15.0 | 15.7 | 15.5 |
| On, first 100 tokens | 15.3 | 18.1 | 14.2 | 17.6 |

Code after code gains 4 to 8% (the first 100 tokens 15 to 20%), prose after code loses 7%. So the start scripts
differ: **on for DeepSeek, off for Qwen** (`WRITE_MEMORY=1` in front of Qwen's start command turns it on). A
prompt part of under about 1,000 new tokens does not empty the pool, so in a running session with a cached
context the wait does not happen.

Both start scripts were checked on the rebuilt daily build (`build-dl-noomp`, 30 Nov 06:42; the binaries of 29
Nov 15:48 are in `build-dl-noomp/bin.bak-2026-11-29`): DeepSeek 400-token replies 13.1 and 14.1 tok/s after
fresh 12,400-token prompts (wait 1.38 s), Qwen 18.6 and 19.3 after 15,500-token prompts.

**A session with the prompt cache** (`bench/session_test.py`: one chat of six turns, DeepSeek Coder, daily build,
writing memory on): 9,842 new prompt tokens read at 216 tok/s and 300 tokens written at 17.2 tok/s; follow-up
turns with 15 to 23 new prompt tokens write 120 tokens at 16.6, 52 at 16.2, and very short replies (18 and 56
tokens) at 11.5 to 12.2; a turn that adds 2,920 prompt tokens reads them at 155 tok/s and writes at 14.4. No
failure. A short prompt call empties only the pool's tail (128 places); waiting for that refill cost each short
turn about 0.3 s, so the wait now applies only to a refill of 256 experts or more (in this session once, 0.8 s
for 547 experts after the 2,920-token turn).

**The blend parameter does not rescue Qwen's prose case** (`MOE_STREAM_VF_PROMPT_SCALE`, the prompt's last tokens
count too; 600-token replies as above): 0.5 gives 20.0 / 21.1 / 19.9 / 19.6, 1.0 gives 19.5 / 20.9 / 18.9 / 19.5,
against 19.5 / 21.5 / 19.7 / 20.6 without it and 20.0 / 19.9 / 21.1 / 19.8 with the writing memory off. Left at 0.

**Where a session's turns stand** (DeepSeek Coder, test build with the engine's timers, one chat with the prompt
cache): after a 9,842-token first prompt 300 tokens at 16.0 tok/s (62% of the picks on the cards; processor 29.2,
cards 41.6, SSD wait 2.5, all 61.2 ms per token); code follow-ups with 15 to 18 new prompt tokens 16.4, 17.2 and
17.5 tok/s (63 to 66% on the cards); a one-sentence prose answer between them 11.1 tok/s (46% on the cards, SSD
1.47%, 88.6 ms per token). So short turns are not slow by themselves; a change of the kind of text is, because it
needs other experts than the cards and the memory hold.

## 2026-11-30 07:20, the uncensored Inkling 2 Mini back on the daily port, and why its writing falls with context

`/ai/models/inkling-196k start uncensored`, measured through the daily port: reads 806 to 820 tok/s (2,330
tokens) and 706 to 722 (47,663 tokens); writes 65.0 (short) and 58.7 tok/s (47,663 tokens of context).

Nothing was changed for Inkling this night. The check made with what the Qwen work taught: is its drop with
context a kernel problem like Qwen's was? No. Inkling has 4 full-attention blocks among its 24 (5, 11, 17, 23;
the other 20 look at the last 1,024 positions only), and two of them are in the looped range, so 8 passes per
token read the whole context cache: keys and values of 8 heads x 128 values in 8-bit, 104 MB per pass at 47,663
tokens, 830 MB per token. At the card's memory speed that is 1.44 ms; the measured extra time per token is
1.66 ms. The attention is at 87% of what the card's memory can deliver, so there is nothing to win there with a
kernel. (Qwen's case was different: its model only needs 2,048 selected positions, and the engine read all.)

## 2026-11-30 07:20 to 07:45, the writing memory with some history: the clean comparison on DeepSeek

DeepSeek Coder, test build with the engine's timers, four replies of 300 tokens, each after a fresh 12,400-token
prompt (Python class, Rust module, Python class, Rust module). The first reply has nothing to remember yet.

| | Reply 1 | Reply 2 | Reply 3 | Reply 4 | Picks on the cards, replies 3 and 4 | Per token, replies 3 and 4 |
|---|---|---|---|---|---|---|
| Writing memory off | 11.8 | 12.5 | 12.5 | 12.5 | 47% | 78 ms (processor 38, cards 51, SSD wait 4 to 5) |
| Writing memory on, run 1 | 11.4 | 13.7 | 15.9 | 16.0 | 63 to 64% | 61 ms (processor 28, cards 42, SSD wait 4) |
| On, run 2 (follower limit 32 swaps) | 12.0 | 14.3 | 15.2 | 16.2 | 62 to 64% | 60 to 64 ms |
| On, run 3 (follower limit 8 swaps) | 12.1 | 14.1 | 15.5 | 15.5 | 62 to 63% | 63 ms |

Per 100 tokens, reply 4: off 10.1 13.6 15.1, on 13.6 17.4 17.5.

So the gain grows with what the engine has seen: nothing on the first reply after a start, +10 to +14% on the
second, **+24 to +30% from the third on** (12.5 to 15.2-16.2 tok/s on 300-token replies after a fresh long
prompt). The earlier five-task run measured mostly second replies and 1,000-token replies, where the old code
catches up by itself, and so showed only +4 to +12%. The pool follower's swap limit (128, 32 or 8 swaps every 4
tokens) makes no difference once the pool is full when the reply starts; it stays at 128.

## 2026-11-30 07:42 to 07:50, the same clean comparison on Qwen: the writing memory goes on there too

Uncensored 4-bit Qwen through its start script on the daily build, four replies of 300 tokens of code (Python
class, Rust module, Python class, Rust module), each after a fresh 15,500-token prompt:

| | Reply 1 | Reply 2 | Reply 3 | Reply 4 | Picks on the cards | First 100 tokens of replies 3 and 4 |
|---|---|---|---|---|---|---|
| Writing memory off | 17.6 | 18.3 | 18.5 | 18.7 | 37 to 46% | 16.8 and 16.2 tok/s |
| Writing memory on | 18.0 | 19.9 | 22.2 | 22.2 | 37, 54, 61, 63% | 21.2 and 20.8 tok/s |

+9% on the second reply and **+19 to +20% from the third on**. The one case measured slower stays as it was
(a 600-token prose reply right after code: 19.7 against 21.1 tok/s), and the wait at the end of a large prompt
part is about 2 s. For a coding agent the gain outweighs that, so Qwen's start script now has `WRITE_MEMORY=1`
as its default too (`WRITE_MEMORY=0 /ai/models/qwen-tokenwing start` gives the old behaviour).

**Check of the shipped default on Qwen** (30 Nov 07:52, daily build, start script with the writing memory on, two
six-turn sessions with the prompt cache, `bench/session_test.py`): no failure in 12 turns. First replies after
12,236 and 7,143 new prompt tokens 20.1 and 22.6 tok/s, code follow-ups 17.5 to 22.3, very short or prose turns
14.0 to 16.3, the turn that adds 3,574 prompt tokens reads them at 155 tok/s and writes at 15.8 to 16.8. The wait
happened three times (1.5 to 1.7 s for about 1,000 experts), never on a short follow-up turn.

State at 07:55: the uncensored Inkling 2 Mini is on the daily port again (`/ai/models/inkling-196k start uncensored`).

## 2026-11-30 07:57, the three models on the same two tests (for choosing the daily model)

`bench/ramp.py` (a 300-token reply after a fresh prompt of about 12,400 to 15,500 tokens, speed per 100 tokens) and
`bench/session_test.py` (six turns with the prompt cache). Inkling through the daily port, the two TokenWing
models on the test port with their start scripts (writing memory on, from the third reply on).

| Model | Reads the fresh prompt | Reply after it, per 100 tokens | Whole 300-token reply | Session: code follow-ups | Session: a turn that adds 3,500 prompt tokens |
|---|---|---|---|---|---|
| Inkling 2 Mini uncensored | 803 to 807 tok/s | 63.3 62.7 63.4 | 62.9 | 61 to 62 | read at 734, written at 62.0 |
| Qwen3.8-Flash-Next uncensored 4-bit | 375 to 400 | 21.2 21.8 23.8 | 22.2 | 17.5 to 22.3 | read at 155, written at 15.8 to 16.8 |
| DeepSeek V4.1 Flash Coder uncensored | 206 to 213 | 13.6 17.4 17.5 | 16.0 | 16.2 to 17.5 | read at 155, written at 14.4 |

Inkling has no slow start (all of it is on the cards; nothing is streamed from memory or the SSD). Its replies
think first: with a budget of 300 tokens the test's answers were all thinking; a plain chat request through the
daily port answers normally (checked).

## 2026-11-30 08:00 to 08:12, which part of the writing memory brings what

The same four 300-token code replies after fresh long prompts, daily build, start scripts.

| | Reply 1 | Reply 2 | Reply 3 | Reply 4 | SSD share of picks, replies 3 and 4 |
|---|---|---|---|---|---|
| DeepSeek, writing memory off | 11.8 | 12.5 | 12.5 | 12.5 | 0.94 to 1.14% |
| DeepSeek, cards' pool part only (`MOE_STREAM_WM_RELOAD=0`) | 12.2 | 13.7 | 15.5 | 15.2 | 0.83 to 1.02% |
| DeepSeek, all of it (as shipped) | 11.4 to 12.1 | 13.7 to 14.3 | 15.2 to 15.9 | 15.5 to 16.2 | 0.52 to 0.64% |
| Qwen, writing memory off | 17.6 | 18.3 | 18.5 | 18.7 | 1.52 to 1.55% |
| Qwen, cards' pool part only | 18.1 | 19.9 | 20.5 | 21.1 | 1.36 to 1.45% |
| Qwen, all of it (as shipped: up to 1,500 experts read back) | 18.0 | 19.9 | 22.2 | 22.2 | 0.99% |
| Qwen, up to 3,000 experts read back | 18.2 | 20.4 | 22.1 | 22.5 | 0.76 to 0.80% |

The pool part (counts kept, pool refilled before the reply) is most of the gain on both models. The
system-memory part (values kept, experts read back) adds about 5 to 8% on Qwen, whose experts are small and
often missing, and little on DeepSeek. Reading back twice as many experts lowers Qwen's SSD share further but
not its speed; the shipped values stay.

State at 08:12: the uncensored Inkling 2 Mini is on the daily port again.

## 2026-11-30 08:14 to 08:27, the writing memory is kept across starts of a model

Until now the first replies after every start of a model had nothing to go by (the counts start at zero), and a
model is started every time the daily model is switched. The engine now writes the counts and values into a
small file next to its usage table (`<model>.gguf.usage.json.wm`, 92 KB for DeepSeek, 283 KB for Qwen) at every
prompt's end and when it stops, and reads it at start. A file that does not fit the model is ignored.
`MOE_STREAM_WM_FILE=0` turns it off.

300-token code replies after fresh long prompts, start scripts (DeepSeek on the test build, Qwen on the daily
build):

| | First reply after a start, no file | First reply after a restart, file loaded | Picks on the cards |
|---|---|---|---|
| DeepSeek Coder | 12.1 tok/s | **15.4** (the second 16.0) | 47% -> 61% |
| Qwen 4-bit | 17.7 tok/s | **21.5** | 38% -> 60% |

The daily build `build-dl-noomp` was rebuilt with it at 08:23 (engine commit `709a90a`). State at 08:27: the
uncensored Inkling 2 Mini is on the daily port.

Check of DeepSeek on the daily build with the saved file (08:28): the first reply after the start 17.1 tok/s
(14.4 18.3 19.4 per 100 tokens, 66% of the picks on the cards), the second 15.0.

## 2026-11-30 08:32, Qwen at 50,000 tokens of context with everything of the night

Daily build, start script as shipped (patch 17, writing memory on, its saved file loaded), 300-token code
replies after fresh 50,683-token prompts: read at 487 to 492 tok/s, written at **19.5 and 19.3 tok/s** (17.0 19.6
22.7 and 16.5 20.5 21.9 per 100 tokens; 62 to 67% of the picks on the cards). The evening before: 14.6 to 14.7
tok/s; after patch 17 alone 16.2 to 17.1. At this context the prompt borrows the whole pool (2,114 places), and
the wait at the prompt's end was 1.9 and 2.6 s. No failure.

State at 08:36: the uncensored Inkling 2 Mini is on the daily port.

## 2026-11-30 08:37, DeepSeek at 40,000 tokens of context with everything of the night

Daily build, start script as shipped (co-processor, writing memory on, its saved file loaded), 300-token code
replies after fresh 40,488-token prompts: read at 200 tok/s, written at **15.9 and 15.3 tok/s** (13.5 16.9 18.2
and 12.8 17.2 16.7 per 100 tokens; 62 to 66% of the picks on the cards). The wait at the prompt's end was 1.44 s
for 803 experts. No failure. (Without the writing memory a 300-token reply after a fresh long prompt ran at 12.5.)

State at 08:44: the uncensored Inkling 2 Mini is on the daily port, and stays there.

## 2026-11-30 08:45, the uncensored Inkling at 103,000 tokens of context (daily port)

Read 103,065 tokens at 504 tok/s, wrote 300 tokens at 52.3 tok/s (65 at short context). The extra time per token
is 3.74 ms; its 8 full-attention passes read 1.79 GB of keys and values per token at this context, which takes
3.11 ms at the card's memory speed. So also here the attention runs at 83% of what the memory can deliver, and the
drop with context is the model's own, as at 47,700 tokens. After a prompt this long the AMD card keeps some
buffers in system memory and later reads are slower until a restart (seen on 29 Nov), so the daily model was
restarted afterwards (08:49) and checked.

## 2026-11-30 09:00 to 10:20, Inkling: what a real OpenCode task costs, and the sampling step (patch 10)

New goal from the owner (08:50): Inkling 2 Mini at 1,000 tok/s reading and 70 tok/s writing at real context sizes,
no loss of accuracy, and faster on real OpenCode tasks.

**What a real task is.** `bench/opencode-task/oc_task.sh` runs one OpenCode task (add two methods, write tests, run
them, fix) on a tiny project: 7 or 8 requests, about 2,000 to 4,000 written tokens, 35 to 67 s. With a warm prompt
cache 93% of the server's time is writing (before this step: 2,162 tokens in 36.6 s, **59.0 tok/s**). OpenCode's
own system prompt is about 8,000 tokens and is read once per server start (706 tok/s), later sessions reuse it.
So for OpenCode the written token decides, and it has to take 14.3 ms for 70 tok/s.

**Where a written token's time went** (9,000 tokens loaded, `bench/gap_probe.py`): 15.5 to 15.6 ms with greedy
picking, but 17.4 to 17.9 ms with the model's own sampling defaults (temperature 1, no top-k, no top-p), which is
what OpenCode gets because it sends no sampling settings for this model. The difference was the pick itself:

| part of the pick, per token | before |
|---|---|
| build a list of {id, logit, p} for all 200,058 tokens (2.4 MB) | 113 to 135 µs |
| reasoning-budget step | 17 µs |
| exp() for every entry, one call each, plus the sum and a division per entry | 807 to 852 µs |
| slower card work afterwards (the list pushes other data out of the processor's cache) | about 0.8 ms |

My first guess (the top-k sort) was wrong: with these defaults top-k is off. A faster top-k that I wrote was
slower on real logits (89 against 71 µs) and is not in the patch.

**Patch 10** (`0010-sampling-exact-vector-dist-and-direct-from-logits.patch`, engine commit `bc031efac`):

1. exp() for 4 floats at once with the same double operations in the same order as the C library's expf (its
   table, its polynomial, its fused multiply-adds). Compared with expf for **all 2,237,661,184 floats** in the
   range: 0 differ. Below the range expf is exactly 0 for all 1,018,170,956 floats, which the code uses for
   ruled-out tokens.
2. The pick works on these vectors. The sum is still added one value after the other in token order, because a
   sum of doubles depends on the order; the division gives the bits of the double division.
3. When the chain only picks from all probabilities, the server samples straight from the logits and builds no
   list (it is built afterwards if a request asks for probabilities).

Exactness, `tests/bench-sampler-vocab`: 21 kinds of input (like real logits, 30% and 90% ruled out, very wide
range, edges of exp's range, sorted, NaN, infinities, lists from 1 to 65,537 entries), 240 to 2,000 draws each,
against a copy of the plain loop: **0 other picks, 0 other probabilities**. In the server
(`bench/ident_probe.py`): 8 seeded requests (plain text, two tool calls, top-5 probabilities, temperature 0.7,
top-k 40) give the same hash of text, tool calls and probabilities with the new code off, on, and on with the
list built afterwards.

| the pick alone, 200,058 tokens (test tool) | per draw |
|---|---|
| plain loop | 651 µs |
| vectors on the list | 337 µs |
| straight from the logits | 168 µs |
| 30% of the tokens ruled out: plain / list / logits | 1,075 / 333 / 207 µs |

What is left of the 168 µs is the one-after-the-other sum (4 processor cycles per token); the exp itself is
hidden behind it.

| writing, 196K context, 9,000 tokens loaded | before | patch 10 |
|---|---|---|
| default sampling (OpenCode) | 55.0 to 56.5 tok/s | **63.1 to 63.7** |
| greedy | 62.3 to 63.8 | the same |
| tool call (seeded) | 60.6 | 62.9 to 63.8 |
| temperature 0.7 | 60.1 | 62.2 to 62.4 |
| with top-5 probabilities | 55.6 | 60.0 |
| real OpenCode task, writing (4 runs) | 59.0 | **63.1 to 63.8** |

All 4 OpenCode runs after the patch finished with passing tests. Off switches: `LLAMA_SAMPLER_DIRECT=0`,
`LLAMA_SAMPLER_DIST_FAST=0`. The daily model runs the new build since 10:05.

Other findings of the morning: the gaps of about 31 ms seen 3 times per 400 tokens in a stream are tokens that
produce no text chunk of their own, not stalls. The gather instructions of this processor are very slow (the
first version with them was no faster than the plain loop). The engine's own library is built without AVX2, so
the vector functions carry their own target attribute and are chosen at run time.

## 2026-11-30 10:20 to 11:10, Inkling: where the card time of a token goes, and the step order (patch 11)

One written token at 9,000 tokens of context after patch 10: 15.7 ms. About 11 ms are the 43 passes on the AMD
card, 3.15 ms the 5 layers on the GTX 1660, the rest the output layer, the pick and the hand-over between cards.

**AMD card: barriers.** A token is 2,010 steps there. Steps that do not depend on each other run together; a
barrier ("finish everything first") separates the groups. Counted with a test switch: **1,486 barriers** per token.
A barrier before every step (524 more) costs 0.76 ms, so about 1.45 µs each. The dumped graph
(`bench/inkling-token/vk_levels.py`) has a longest dependency chain of **978** steps: an ideal order needs 977.

**Patch 11** (`0011-vulkan-step-order-by-dependency-levels.patch`, engine commit `f593db489`) puts the steps of a
token's graph in order of their dependency level. Which nodes form a step is taken from a recorded run of the same
graph in the old order, so the engine's own merged steps stay as they are. Same 2,010 steps, **1,061 barriers**.

| 196K context, 9,000 tokens loaded, server on the performance cores | old order | patch 11 |
|---|---|---|
| ms per written token, normal state (3 + 3 runs of 3 requests) | 15.77 to 15.81 | **15.48 to 15.59** |
| tok/s | 63.3 | **64.4** |
| the same 11 seeded requests (text, tool calls, top-5 probabilities) | hashes | the same hashes |

The daily model on the new build (11:05): 64.3 to 64.5 tok/s in `quick_probe.py`, reading unchanged (818 tok/s for
8,676 tokens). Real OpenCode task, 2 runs: wrote at **64.4 and 64.9 tok/s**, tests pass (this morning 59.0, after
patch 10 63.1 to 63.8). Off switch: `GGML_VK_LEVEL_ORDER=0`.

The gain is smaller than barriers × 1.45 µs (0.26 instead of 0.6 ms): removing a barrier between two tiny steps
saves less than adding one between large ones. 83 barriers above the minimum are left.

**A slow state, not explained.** With either order some requests take 16.0 to 16.3 ms per token instead of 15.5,
for 20 to 40 s at a stretch. On the efficiency cores only it is always slow (16.05 to 16.29); on the performance
cores only it still happens. The main thread uses a steady 9.2 ms of processor time per token; nothing else in the
server is busy. Seen while measuring: the AMD card's clock moves between 1,940 and 2,430 MHz during writing
although perf-mode asks for the top step, and the processor uses a sleep state with 1 ms wake-up time 60 to 90
times per token (all cores counted). A run of 14 requests with both sampled caught no slow request, so there is no
comparison yet. Tools: `mode_probe.py`, `mode_probe2.py`.

**GTX 1660: its 5 layers** (`cuda_profile_patch.py`, every step waited for, so the times are high): experts
1.28 ms per token (108 to 137 µs per step), the large matrices 1.0 ms (46 µs for 2304 → 3072 in q8_0), attention
0.23 ms, and about 270 steps in all. It reads its weights at 110 to 220 GB/s. A plain read kernel
(`membench.cu`) reaches 205 to 210 GB/s on a matrix of that size and 270 to 300 GB/s on 21 to 64 MB; an empty
kernel costs 1.1 µs queued and 4.7 µs when waited for. So its steps are 20 to 60% slower than a plain read. CUDA
graphs save only 0.1 ms per token. The card runs at its top clocks while writing (P2, 1,905 / 6,801 MHz).

**Placement and memory.** AMD card at 196K: weights 11,754 MiB, context cache 3,264 + 112 MiB, work buffer for
512-token prompt batches 741 MiB: 15.9 of 16.37 GB. Layers are 575 MiB (0 to 5, 18, 19), 584 MiB (6 to 17) and
818 to 830 MiB (20 to 23: their experts are Q5_K and Q8_0); a token reads 63, 72 and 78 to 90 MiB of them. The
1660 holds 18 to 22, the layers that read least per stored byte, with no loop and no full attention: the best
choice for the memory there is. One more layer on the AMD card would save 0.37 ms per token and needs 0.58 GB;
0.49 GB are free.

Not tried: merged steps that shorten the dependency chain on the AMD card (195 copies per token, the weighted sum
of the experts), kernels for the 1660 that read nearer to its memory speed, and everything for reading (the
expert shader for prompt batches).

State at 11:10: goal not reached. Writing 64.5 tok/s (goal 70), reading 820 tok/s (goal 1,000). The uncensored
Inkling 2 Mini runs on the daily port with patches 10 and 11.
