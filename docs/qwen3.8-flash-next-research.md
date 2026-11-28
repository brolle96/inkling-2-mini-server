# Qwen3.8-Flash-Next: research before the first load

Started 2026-11-28 evening. The model has not been loaded yet. This file collects what we know before the first test.
Section 1 was checked on the server (read-only). Section 2 is web research; items marked * are web claims that
nobody has verified here.

## 1. Checked on the server

### 1.1 What is in the file

Read from the file headers with `bench/tensor_types.py`. The file is called "3-bit", but it mixes six weight formats.

| Part of the model | Format | Bits per weight | Size, MiB |
|---|---|---|---|
| Lookup table `per_layer_token_embd.weight` (320,001,536 rows x 160) | IQ4_NL | 4.5 | 27,466 |
| Expert output matrices (`ffn_down_exps`), 45 layers | IQ4_NL | 4.5 | 20,250 |
| Expert output matrices, layers 8, 10 and 13 | Q2_0 | 2.25 | 675 |
| Expert input matrices (`ffn_gate_exps` + `ffn_up_exps`), 26 layers | IQ2_S | 2.5 | 13,325 |
| Expert input matrices, 21 layers | IQ3_XXS | 3.06 | 12,863 |
| Expert input matrices, layer 47 | IQ4_XS | 4.25 | 850 |
| Everything else (attention, state blocks, shared experts, routers, both vocabulary tables) | Q6_K, Q8_0, F32, BF16 | 6.6 to 32 | 4,314 |

- All experts together: **47,963 MiB**. One layer's experts are 738 to 1,300 MiB. One expert is 1.4 to 2.5 MiB.
- Per written token the model uses 10 experts in each of 48 layers: about **938 MiB of expert weights per token**.
- More than half of the layers (26 of 48) have 2.5-bit expert input matrices. So the quality question is about a
  file that is partly below 3 bits.
- The lookup table has 90 bytes per row. By my reading of the header (16 hash heads), a token needs about 16 rows.
  It is used by one layer only (layer 1).
- There are no `.scale` tensors in this file. The problem that kept Inkling's experts off the AMD card does not
  apply here.

Other settings in the header that the hand-over note did not list: 24 attention heads but only 2 key/value heads of
256 values; a residual stream that is 4 x 2,560 wide ("hyper connections", low rank 320); state blocks with inner
size 6,144; tokenizer type `qwen35`; chat template of 9,993 characters with image and video parts.

### 1.2 What our llama.cpp does with it (source of commit `8e23278c7`, not run)

- The model code is there: `src/models/qwen4exp.cpp`.
- **The lookup table can be read row by row, but only with the right flags.** It is marked for on-demand reading
  (`TENSOR_READ_LAZY`): never locked in memory, and the rows a prompt needs are fetched ahead. The flag is
  `-lzm, --lazy-mode` with the default `auto`: on for tensors over 4 GiB. But `auto` switches itself **off** when
  the model is not memory-mapped and one of the devices does not support memory mapping. Then the whole 27 GiB
  table is loaded into memory. A user hit exactly this (issue 29932). So always pass **`--load-mode mmap -lzm on`**
  for this model, and never `--load-mode none` (which `bench/start-test.sh` uses for Inkling).
- **The AMD card's Vulkan code accepts every weight format in the file** for the normal and the expert matrix steps
  (IQ2_S, IQ3_XXS, IQ4_XS, IQ4_NL, Q2_0, Q6_K, Q8_0, BF16, F32). The NVIDIA (CUDA) code does too.
- The special steps of this model (position indexer, top-k, hyper connections, state-block convolution, cumulative
  sum) are in the support lists of the Vulkan, CUDA and processor code. Each has conditions that I did not read line
  by line. The log of the first load will show whether any step falls back to the processor.
- **Automatic placement (`-fit on`, the default):** first everything that is not an expert goes on the cards. Then
  whole layers with their experts are added from the front until the cards are full. The other layers keep their
  experts in system memory.
- **Expert cache (`--moe-cache-mib`):** one cache per card for the layers whose experts are in system memory. It keeps
  experts by how recently and how often they were used. A miss is uploaded to the card, or computed on the processor
  (`--moe-cache-cpu-share`). With the cache on, the cards cannot work in parallel on a batch.
- **A built-in recorder:** the variable `LLAMA_MOE_CACHE_TRACE` writes down which experts every token chose, "for a
  simulator of the cache". With it we can measure ourselves how often experts repeat, and which cache size pays off.

- **Chat template in the file** (read, not run): it carries a note "Unsloth fixes - developer role, merged system
  messages, tool calling". Tool calls use the form `<tool_call><function=name><parameter=key>value</parameter>
  </function></tool_call>`. Thinking is on by default (`<think>`). The template knows three switches:
  `enable_thinking` (false turns thinking off), `reasoning_effort` (a low setting adds "keep your thinking brief"
  to the system text) and `preserve_thinking`.

### 1.3 Memory arithmetic (my calculation, not measured)

| | MiB |
|---|---|
| Both cards, usable | 22,126 |
| System memory, available | about 45,000 |
| **Together** | **about 67,000** |
| Experts | 47,963 |
| Everything else except the lookup table | 4,314 |
| **Needed in memory for full speed** | **about 52,300** |
| Left for context, working space and the system | about 14,800 |

So only the 27,466 MiB lookup table has to stay on the disk. All experts can be in memory if about 8,000 MiB or
more of them sit on the cards. The hand-over note said the experts do not fit; that is true for system memory
alone, not for system memory and cards together.

Context memory looks small for this model: 12 full-attention layers with 2 key/value heads of 256 values. My
estimate is under 1 GB per 65,536 tokens with an 8-bit cache. The first load will show the real number.

### 1.5 SSD speed, and what it means for files that do not fit (measured 18:40; estimates are mine)

The drive is a WD Blue SN5000 2TB on a full-speed PCIe 4.0 link. Measured with `bench/ssd_read_test.py` (table in
`bench/results.md`): **about 4,300 MiB/s when whole experts are read by 4 or more readers** (2,200 experts per
second), 2,700 MiB/s with one reader, and only 700 MiB/s per thread in small 128 KiB pieces, which is how a
memory-mapped file is read.

The hard limit for any engine is: SSD speed divided by the bytes that must come from the disk per token. Expert
use in this model is close to uniform (section 2.4), so the share read from disk is about the share that does not
fit. With about 60,000 MiB of weights in memory (cards and system memory together):

| File | Weights without the lookup table, MiB | Not in memory | From disk per token, MiB | Limit from the disk, tok/s |
|---|---|---|---|---|
| UD-IQ3_XXS (ours) | 52,300 | 0 | 0 | none |
| UD-Q3_K_XL (89.5 GB) | 57,900 | 0 | 0 | none (small margin) |
| UD-IQ4_XS (93.7 GB) | 61,900 | about 3% | about 35 to 45 | over 90 |
| UD-Q4_K_XL (111.3 GB) | 78,700 | about 23 to 26% | about 330 to 370 | about 12 to 13 |

The limit only counts the reading. The calculating takes time too (stock llama.cpp: 12 to 24 tok/s when everything
is in memory). An engine that reads ahead while the cards work can come close to the lower of the two numbers. A
program that stops and waits for each read adds the two times. For UD-IQ4_XS the disk hardly matters: a few percent
on disk costs little even with plain llama.cpp.

**Correction after the report in section 2.7:** the table above assumes that every expert is used equally often.
That is too pessimistic. Measurements by others show that about a quarter of the experts cover 58 to 70% of all
picks. An engine that keeps the most-used experts in memory reads much less from the disk than the table says, so
the disk limit for the 4-bit file is well above 12 tok/s. The measured numbers in section 2.7 are the better guide.

### 1.6 Download of the 4-bit file and the 8-bit lookup table (started 2026-11-28 18:54, owner's decision)

From `huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF`, one file after the other, at the line's full 12 MB/s.
Expected end: about 22:05. The script resumes if it is run again:
`/ai/models/Qwen3.8-Flash-Next-UD-Q4_K_XL/fetch-q4.sh` (log: `download.log` in the same folder). It checks all
SHA-256 checksums at the end against the publisher's values (`expected.sha256.txt` in each folder).

| File | Size, GB | Where |
|---|---|---|
| UD-Q4_K_XL part 1 (settings) | 0.01 | `/ai/models/Qwen3.8-Flash-Next-UD-Q4_K_XL/` |
| UD-Q4_K_XL part 2 | 49.72 | same folder |
| UD-Q4_K_XL part 3 | 32.80 | same folder |
| UD-Q4_K_XL part 4 (4-bit lookup table) | 28.80 | **not downloaded**: the publisher's checksum is the same as part 4 of the 3-bit file we have, so it is a hard link to that file (no extra disk space) |
| 8-bit lookup table `Qwen3.8-Flash-Next-engram-Q8_0.gguf_file` | 54.40 | `/ai/models/Qwen3.8-Flash-Next-engram/` |

So 136.9 GB is downloaded instead of 165.7 GB.

How to use the 8-bit table (publisher's README in the `engram` folder; our build has the flag): add
`--ple /ai/models/Qwen3.8-Flash-Next-engram/Qwen3.8-Flash-Next-engram-Q8_0.gguf_file` to the start command.
llama.cpp then ignores the file's own table. No renaming is needed. It works with the 3-bit file too.

Seen in the publisher's file list, **not downloaded**: the draft head that the 3-bit and 4-bit files lack (open
question of section 2.1). `mtp-Qwen3.8-Flash-Next-Q8_0.gguf` is 4.14 GB; a 4-bit version is 2.79 GB, and "shared"
versions are 1.91 to 2.79 GB. Whether llama.cpp's `--spec-type draft-mtp` uses it for this model is not checked.

### 1.7 TokenWing built and the 3-bit file repacked (2026-11-28 19:04 to 19:17, owner's decision)

Nothing has been run on a card yet: the Inkling server still held both cards.

- **Source:** `github.com/runmyai/tokenwing`, branch `main`, commit `2397632` (release 0.2.0 of 21 November), a
  shallow copy in `/ai/tokenwing` (217 MB). It reports itself as version `0.8.0-dev`.
- **Build:** `/ai/tokenwing/build-hip`, ROCm for the AMD card, the same settings as our working ROCm build of
  llama.cpp: `-G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_HIP=ON -DROCM_PATH=/usr
  -DCMAKE_HIP_ARCHITECTURES=gfx1030 -DGPU_TARGETS=gfx1030 -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_UI=OFF
  -DFETCHCONTENT_FULLY_DISCONNECTED=ON`. It took about four minutes and gave warnings only. Programs:
  `llama-server`, `llama-cli`, `llama-completion`, `llama-gguf-split`, `llama-moe-trace` (records which experts a
  text picks) and `llama-moe-decode-batch` (compares outputs).
- **No data can leave.** Read in `tools/server/server-usage-stats.cpp`: the daily usage record goes to a Google
  Firestore database and the update check to `runmyai.org/api/releases`. `DO_NOT_TRACK=1` switches both off. On
  top of that our build has no HTTPS support (`-DLLAMA_OPENSSL=OFF`), and the code then sends nothing at all.
  The build itself needed no network either.
- **One system package was added** for the repack tools: `python3-numpy` 2.5.5 from the Fedora repository
  (`dnf remove python3-numpy` undoes it).
- **The repacked file:** `/ai/models/Qwen3.8-Flash-Next-UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS.tokenwing.gguf`,
  83.63 GB. The tool read it back and reported: all 83,615,413,760 tensor bytes identical to the source, all 1,224
  tensors on 4,096-byte boundaries. The weights are the same as in the file we downloaded.
- **How it was made:** TokenWing's tools do not accept Unsloth's split layout, where part 1 holds settings only
  (the index tool calls it "a partial download", and the sidecar tool then fails on the header). So the four parts
  were merged first with `llama-gguf-split --merge` (25 seconds) into `...-merged.gguf` (83.63 GB), and that file
  was repacked with `tokenwing-tools/experts/make_model_file.py` (61 seconds to write, 198 to check). The merged
  file is only an intermediate copy and can be deleted.
- **The rule on expert sizes** is looser than TokenWing's notes say: the code needs every expert slice to be a
  multiple of 512 bytes (ours all are), not of 4,096.

Open before the first run:

- TokenWing's notes give full start commands for NVIDIA cards and for processor-only use, and only for the models
  Flint and Ling. There is **no published command for this model and none for an AMD card**. The command has to be
  put together from the Ling command and the flags for this model family in `docs/settings.md`
  (`--moe-stream-ple-late`, `--moe-stream-hc-share`, `--moe-stream-rs-window` and others). Its notes say that
  without the full set of flags most speed-ups are off.
- Its commands start the server through `systemd-run` with a memory limit and no swap, so only the server is
  stopped if memory runs out.
- The notes have a profile for a 6 GB NVIDIA card. So TokenWing on the GTX 1660 SUPER (its best-tested path, but
  our slow card) is a second thing to try next to the AMD card.

### 1.4 State of the server (2026-11-28 18:20)

- The optimized Inkling server is running on the daily port and uses both cards. A Qwen test needs it stopped
  first. That is the owner's decision.
- Full-performance mode is on. The four model files are in place. 1.6 TB of disk is free.

## 2. Web research

Six research agents (Opus, medium effort, web only), 2026-11-28 evening. Everything in this section is a web claim
that nobody has verified here. "Publisher" means the number comes from the maker of the model or file.

### 2.1 Is the 3-bit file good enough for coding?

Short answer: **not known. It is about even with Inkling 2 Mini, with low confidence.** Nobody has tested this
3-bit file against Inkling 2 Mini with the same test.

At full precision (publisher numbers, only two tests are shared by both model cards):

| Test | Qwen3.8-Flash-Next | Inkling 2 Mini | Qwen3.8-27B |
|---|---|---|---|
| DeepSWE 1.1 | 58.7 | 48.2 | 42.2 (same on both cards, so this test is comparable) |
| Multilingual | 81.0 | 73.7 | 73.8 / 70.0 (the cards disagree, so not comparable) |

So at full precision Flash-Next is clearly ahead (+10.5 on DeepSWE). The question is how much the 3-bit file loses.

Loss of the Unsloth files, measured by Unsloth (share of tokens where the file picks the same first choice as the
full model, and the divergence):

| File | Size, GB | Same first choice | Divergence |
|---|---|---|---|
| **UD-IQ3_XXS (ours)** | 83.6 | **85.4%** | **0.165** |
| UD-Q3_K_XL | 89.5 | 88.3% | 0.107 |
| UD-IQ4_XS | 93.7 | 89.6% | 0.084 |
| UD-Q4_K_XL | 111.3 | 92.3% | 0.047 |
| Q8_0 | | 94.1% | 0.027 |

For comparison: the Inkling file is almost lossless (ggml-org reports a divergence of 0.0029 for the native-format
file; another model and text, so only a rough comparison).

Other evidence:

- ISTA-DASLab measured their own 3-bit file (75.8 GB): LiveCodeBench 86.3 against 87.4 at full precision.
- Unsloth says even their 1-bit file still scores DeepSWE 54.0. No coding table for our file.
- User reports are mixed: one user got 89% on 128 own tasks with a 3-bit file (72% for Qwen3.8-27B); another called
  IQ3_XXS "significantly degraded"; several prefer IQ3_S. One blog saw broken tool calls with IQ3_XXS on the Strata
  engine, and a linked issue says the same weights worked in llama.cpp.
- No independent test of either model (vals.ai, Artificial Analysis) was found.

Other files that exist:

- Unsloth: the table above. The lookup table can be swapped separately (28.8 GB as IQ4_NL, up to 102 GB).
- bartowski: IQ3_XXS 88.0 GB, IQ3_M 93.2, IQ4_XS 97.7 ("recommended"), Q4_K_M 119.6.
- ISTA-DASLab: precision chosen per layer; IQ3_XXS 75.8 GB, IQ3_S 83.6 GB; also a "Coder" build with half of the
  experts removed.
- No other model at or above the Inkling baseline was found for this machine.

What this means for us (my reading): the lookup table stays on disk, so what counts is the file size minus 28.8 GB.
UD-Q3_K_XL would need about 57,900 MiB in memory and UD-IQ4_XS about 61,900 MiB, against about 67,000 MiB that we
have. A better file may still fit, at the cost of a 6 to 10 GB bigger download (about two hours for the whole file).

**Check of the two model cards (both pages fetched a second time, directly):** the numbers above are on the pages.

- Inkling 2 Mini card (released 20 November 2026): DeepSWE v1.1 48.2, SWE-bench Verified (bash only) 79.2,
  SWE-bench Pro v2 Hard 77.9, Multilingual (bash only) 73.7, Terminal Bench v2.1 71.6, Vibe Code Bench 77.9. The
  same card gives Qwen3.8-27B: DeepSWE 42.2, Verified 77.8, Terminal Bench v2.1 73.0. Flash-Next is not on that card.
- Qwen3.8-Flash-Next card: DeepSWE 1.1 58.7, SWE-bench Pro 62.5, Multilingual 81.0, NL2Repo-Bench 48.1,
  LiveCodeBench v6 91.9. It calls the model an "experimental preview" of the Qwen4 architecture.
- The Qwen card states "125B with 6B activated, plus 51B n-gram embedding and 4B MTP". The MTP part is a built-in
  draft head for faster writing. **Our file has no MTP tensors** (checked in the tensor list of section 1.1). Open
  question: does a separate file with that head exist, and does llama.cpp use it for this model?
- Publisher's sampling: with thinking, temperature 1.0, top-p 0.95, top-k 20, presence penalty 0. Without thinking,
  temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5.
- Publisher's thinking switches: `enable_thinking` (send `chat_template_kwargs: {"enable_thinking": false}` to turn
  it off), `preserve_thinking`, and `reasoning_effort` with the levels xhigh, medium and low.

Sources: thinkingmachines.ai/model-card/inkling-2-mini, huggingface.co/Qwen/Qwen3.8-Flash-Next,
unsloth.ai/docs/models/qwen3.8-next, huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF,
huggingface.co/bartowski/Qwen3.8-Flash-Next-GGUF, huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF,
huggingface.co/ggml-org/Inkling-2-Mini-GGUF, news.ycombinator.com/item?id=49953495, arxiv.org/html/2610.20353v1.

### 2.2 A coding test for the two models

There is no test with published scores for both models that we could repeat at home. So the plan is to compare the
two models with each other on the same tasks.

Recommended:

- **Main test: Aider Polyglot run through Harbor with OpenCode as the agent.** 225 tasks in 6 languages; unit tests
  decide pass or fail. Harbor runs OpenCode in a container, so tool calling is tested the way it is used every day.
  A slow model needs an estimated 6 to 10 minutes per task, so all 225 tasks would take 22 to 37 hours. A fixed
  sample of 100 tasks takes about 10 to 17 hours. Inkling is about four times faster and can run all 225.
- **Quick check (under 1 hour):** the same setup with one "hello world" task and then 5 tasks. It shows that the
  endpoint, tool calls, time limits and context size work before the long run.
- **Option:** SWE-bench Verified Mini (50 tasks in real Python projects), 13 to 25 hours for the slow model. With
  only 50 tasks it shows big gaps only.

Outline of the commands (adapted from a Harbor example for another setup; not a tested recipe for llama.cpp):

    uv tool install --upgrade harbor
    harbor datasets list
    harbor run -d <aider polyglot name> -a opencode -m openai/<preset name> \
      --ae "OPENAI_API_KEY=<key>" --ae "OPENAI_BASE_URL=http://<server>:<port>/v1" \
      -n 1 -l 100 --timeout-multiplier 4
    harbor view ./jobs

How sure a result is (the agent's own calculation): with 225 tasks the error bar is about ±6.5 points, with 100
tasks about ±10, with 50 tasks about ±14. One run can differ from the next by 2 to 6 points even with the same
settings. So a gap under about 7 to 10 points is a tie. Compare task by task, and repeat the fast model.

Tests that do not fit: Terminal-Bench (over 40 hours, needs 50 to 150K context per step), LiveCodeBench (no tools,
18 to 37 hours), SWE-bench Pro and DeepSWE (far too big).

Pitfalls with llama.cpp as the backend:

- Harbor's time limits assume fast cloud models: raise them.
- A prompt longer than the context gives an error (HTTP 400). OpenCode's own system prompt is large.
- Thinking can eat the time budget: cap it with `--reasoning-budget` and keep one fixed setting per model.
- Count tasks that failed on tool-call format separately from tasks the model got wrong.
- Set each model's recommended sampling (the server default temperature is 0.8). Keep the prompt cache on.
- Fix the task list (`-i` / `-x`), because it is not known whether `-l 100` picks the same tasks each run.

One conflict between the agents, now settled: this agent found nothing under the name "Inkling 2 Mini", but the
model card exists (see the check at the end of section 2.1). Its statement "no test has published scores for both
models" is therefore wrong for DeepSWE 1.1 and Multilingual; the advice to compare the two at home still holds.

Sources: docs.harborframework.com (quick start, run-a-job), vercel.com/docs/ai-gateway/coding-agents/harbor.md,
aider.chat/docs/leaderboards, hal.cs.princeton.edu/swebench_verified_mini, mini-swe-agent.com,
arxiv.org/html/2602.07150v2 (run-to-run variation).

### 2.3 State of llama.cpp support

Short answer: **our llama.cpp (commit `8e23278c7`) should load and run the model. No update is needed first.** The
AMD card through Vulkan looks like the safest path. The NVIDIA card and ROCm both have open bug reports.

- Support was added by pull 27742 (merged 27 August 2026), with many fixes since. Nothing for this model was merged
  after our commit. Open pulls to watch: 33190 (type checks, tested with this model), 33007 (draft, sparse
  attention), 33232 and 33234 (Vulkan fixes).
- **NVIDIA card risk.** Our GTX 1660 SUPER is of the "Turing" generation. Two open reports for this model on that
  generation: an error at load on a Quadro RTX 6000 with CUDA 13.4/13.5 (issue 32340, Windows), and a `TOP_K
  failed` crash on RTX 2080 Ti cards that can take days to appear (issue 32736). No fix for either.
- **ROCm risk.** Two reports of a hang at load with memory mapping or `--cpu-moe` on newer AMD cards (issues 29149
  and 29894), both closed without a fix. One open crash with a 4-bit context cache and a large expert cache (32639).
- **Vulkan.** No bug report for our card generation with this model. One report of "/" spam on a newer card came
  from an experimental driver switch (`RADV_EXPERIMENTAL=transfer_queue`): do not set it.
- **Two different cards in one process:** no report for this model. A fix for the expert cache with experts chosen
  on another backend (pull 33133) is already in our build.
- **Weight formats on Vulkan:** llama.cpp's own test table lists every format in our file as supported for the
  matrix steps and for row lookups. This agrees with what I read in the source (section 1.2).
- **Lookup table:** it is pinned to the processor side; trying to place it on a card aborts (issue 29932). A
  reviewer estimated that about 6 GB of it ends up in the system's file cache during use, where it competes with
  the experts for memory. See the flags in section 1.2.
- The publisher and Unsloth give no start command for machines where the model does not fit on the cards.
  Unsloth's notes on system memory contradict each other ("works on 32GB" and "at least 75 GB").

Sources: github.com/ggml-org/llama.cpp pulls 27742, 29599, 29887, 33133, 33190 and issues 29932, 30768, 29149,
29894, 32340, 32736, 32639; docs/ops/Vulkan.csv; unsloth.ai/docs/models/qwen3.8-next.

### 2.4 Where to put the experts, and the speed to expect

Short answer: **put whole layers of experts on the cards with `--n-cpu-moe N`, keep the other experts in system
memory, leave the lookup table on disk. Expect about 12 to 24 tok/s writing with stock llama.cpp, and slow prompt
reading.** The speed figure is the agent's estimate from reports on similar machines; none has an AMD card like ours.

Why not the expert cache:

- **The cache keeps a second copy.** A cached expert is on the card and still in system memory. So the cache does
  not reduce the memory needed, and all experts (47,963 MiB) do not fit in our system memory alone. Layers placed
  on a card with `--n-cpu-moe` have no copy in system memory. This agrees with the arithmetic in section 1.3.
- **Expert use is close to uniform.** There are few "hot" experts. Measured hit rates on one RTX 4090: 72% with a
  6.5 GB cache, 77% with 11 GB. On a slow link the break-even was estimated at about 79%.
- **The cache only works for batches of 32 tokens or fewer** (pull 29887), so it does not help prompt reading.
- **Bad reports on our card generation with Vulkan:** an RX 6900 XT user had load failures and got slower with the
  cache (issue 30697, on Qwen3.6: 26 tok/s without, 16 with a 4 GB cache). Another user got endless `/////` output
  with the cache on Vulkan, while ROCm worked and was about twice as fast. This matches our own Qwen3.6
  measurement (cache halved the speed).
- If the cache is tried at all: with `--moe-cache-cpu-share` near 1 (misses run on the processor), and on ROCm.

Speed reports for this model with stock llama.cpp (forum posts):

| Machine | File | Settings | Read, tok/s | Write, tok/s |
|---|---|---|---|---|
| RTX 5070 Ti + 5060 Ti, 64 GB | IQ3_XXS | automatic fit, 32K | 87 | 23.3 |
| RTX 5070 Ti 16 GB, about 62 GB memory in use | IQ3_XXS | `--cpu-moe` | 53 to 176 | 20 to 24 |
| RTX 3090, 128 GB DDR4-3600 | Q4_K_XL | `--n-cpu-moe 41`, 8-bit cache | 65 | 19 |
| RTX 3060 12 GB, 64 GB DDR4-2666 | Q2_K_XL | `-ncmoe 44` | 215 | 18 |
| RX 9070 XT, Vulkan | IQ1_S | `-ngl 8 --cpu-moe` | | about 6 |

Note the reading speeds: 53 to 215 tok/s, against about 590 for Inkling here. A first prompt of 15,000 tokens (a
coding agent's instructions and tool list) would take one to five minutes. After that the prompt cache helps.

The higher numbers in section 2.6 (33 to 51 tok/s) are from other engines (tandem.cpp, colibri), not stock
llama.cpp.

Context memory (measured by a user, issue 30005): 10.9 KiB per token for the attention cache plus 3.2 KiB for the
indexer. That is about 0.9 GiB at 65K, 1.8 GiB at 131K and 3.5 GiB at 262K. This matches my estimate in 1.3.

Known problems to watch for:

- An 8-bit cache (`-ctk q8_0 -ctv q8_0`) crashed on an early build (`self_k_rot`); the workaround was
  `LLAMA_ATTN_ROT_DISABLE=1`. Later users ran it without problems. Not known for our commit.
- A separate crash with several slots: use `--parallel 1` (we already do).
- `--load-mode dio` with a large cache caused out-of-memory crashes.

Open work in llama.cpp that may help later: pull 32076 (fewer waits, 3 to 25% on CUDA), 30594 (pre-filled cache,
mixed execution), 31850 (separate upload path, no gain claimed).

Not found: a comparison of processor speed between this file's formats and the Q3_K formats for this model; any
advice on read-ahead, swap or huge pages; sizes of the working buffers.

What this means for the bigger files (my calculation): the cards can hold about 19,000 MiB of weights after
context and working space. Then system memory must hold about 33,300 MiB for our file, 38,900 MiB for UD-Q3_K_XL
and 42,900 MiB for UD-IQ4_XS, out of about 45,000 MiB. So UD-Q3_K_XL fits with a small margin; UD-IQ4_XS does not
fit safely.

Sources: github.com/ggml-org/llama.cpp pulls 29887, 30966, 30112, 31233, 31853, 32076, 30594, 31850 and issues
30697, 31675, 30005; huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF discussions 3 and 24;
github.com/kekzl/imp/issues/2613.

### 2.5 Chat template, tool calling and thinking

Settings to start with on the server (source in brackets):

- `--jinja`: needed for tool calls. (llama.cpp issue 30078)
- Sampling for thinking mode: `--temp 1.0 --top-k 20 --top-p 0.95 --min-p 0 --presence-penalty 0`. (Qwen and
  Unsloth model cards) The presence penalty can be raised, up to 2, against loops.
- `--chat-template-kwargs '{"reasoning_effort":"medium"}'`. (Unsloth docs) In the template the default is the
  highest level, which tells the model to think carefully; "medium" adds no extra text. Qwen warns that lower
  effort can cause more failures and retries in agent work.
- `--reasoning-format deepseek`: the thinking goes into its own field. (llama.cpp server docs)
- `--reasoning-budget 8192` with `--reasoning-budget-message "Let me provide my answer now."` (one user's setup).
  Caution: Unsloth saw early stops only when thinking was cut short, so keep the budget generous.
- Keep earlier thinking in the conversation (`--reasoning-preserve`, on by default). Qwen recommends it for agents.

All of these flags exist in our build (checked in its help text), and so do `--ple` / `--shard` (give extra model
files by hand) and `--spec-type draft-mtp`.

Settings to start with in OpenCode v2 (from its docs):

- `settings.chunkTimeout`: the default is 15 minutes between pieces of an answer; `false` switches it off. Long
  silent thinking at 10 to 20 tok/s can hit it.
- `limit.context` below the server's context, and `limit.output` around 32768.
- `compatibility.reasoningField: "reasoning_content"`, so OpenCode sends the earlier thinking back.
- `compaction.auto: true`.

How tool calls are parsed: llama.cpp has no named handler for this model's format. Its automatic parser reads the
template and handles the tagged form. The one upstream report of broken tool calls (issue 30078) was caused by the
reporter's own patch.

Warning signs for our exact file:

- Unsloth discussion 118 (27 November): UD-IQ3_XXS repeats one word until it hits the limit. No fix given.
- One guide saw wrong tool arguments and invented tool names with IQ3_XXS and calls files below 4 bits unreliable
  for agents (on the Strata engine, see section 2.1).
- The template gives an error if a system message is not first. A mid-conversation system message (as Claude Code
  sends) breaks it (discussion 92). Not known whether OpenCode does this.
- Unsloth re-uploaded the files on 5 October and 4 November ("Better UD 3.1 quants"). Our download is from
  28 November and matches the published checksums, so it is the current version.

Context: the publisher's limit is 262,144. One user ran an 8-bit cache at 131K without tool problems. No official
minimum for agent use was found. A tutorial used a 131K server context with OpenCode limited to 65,536.

Not found: any report of this model in OpenCode; how the `--reasoning-effort` flag (instead of the template
setting) behaves with this template (values such as "high" may give an error).

Sources: huggingface.co/Qwen/Qwen3.8-Flash-Next (and its chat_template.jinja), unsloth.ai/docs/models/qwen3.8-next,
huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF (discussions 92, 96, 106, 118), opencode.ai/docs (providers, models,
config), github.com/ggml-org/llama.cpp issues 30078 and 27107, pull 18994, docs/autoparser.md.

### 2.6 Other engines

Short answer: **tandem.cpp is the one rival worth testing**, after stock llama.cpp with its own expert cache.

| Engine | Reads our file? | AMD path | Tested on our card generation? | Sends data out |
|---|---|---|---|---|
| tandem.cpp v0.5.2 (27 Nov) | Yes | ROCm | One user report on an RX 6800 | Nothing stated |
| colibri v2.2.0 (22 Nov) | Yes, after `coli import` | Vulkan | No | Nothing stated |
| TokenWing v0.2.0 (21 Nov) | No, own 84 GB format | ROCm and Vulkan packages | Package lists RX 6000 | Yes, unless switched off |
| Strata 0.2.23 | Not our file (75.8 GB download) | ROCm, "experimental" | No | Daily update check |

- **tandem.cpp** (`ewhacc/tandem.cpp`, MIT): a patch on a llama.cpp of 28 October. Keeps the most-used experts in a
  cache on the card, lets the processor compute part of the misses, reads the rest from memory or disk, and tunes
  the split itself. Author's numbers for this model (IQ3_S file): 76.5 tok/s on an RTX 5070 Ti 16 GB with 64 GB of
  memory, 50.9 with 32 GB. A user built it for our card generation (RX 6800, ROCm 7.2.4, `-DGPU_TARGETS=gfx1030`)
  without changes; on a smaller model it was slower than stock at first and faster once the cache was warm (54
  against 30). An independent test on an RX 9070 XT: tandem 45.5 against 32.6 for stock llama.cpp with its expert
  cache. No Vulkan. Nothing about an AMD and an NVIDIA card together. Cost: no download, a ROCm build by hand.
- **colibri** (`JustVugg/colibri`, Apache 2.0): lists Unsloth's 3-bit file; 33 tok/s on Vulkan and 41.5 on CUDA on
  an unnamed card. Its measured runs used 62 GB of system memory (we have 46). Never tested on our card generation.
- **TokenWing**: needs its own file layout, so a new 84 GB download. No speeds published for this model.
- **Strata**: our file is not supported, needs about 53 GB of system memory, and says mixed AMD/NVIDIA runs are not
  supported.
- Nothing was found about RustingStrata or RedStrata for this model. ds4 (antirez) runs it on Metal or CUDA only.
- No speed report for this model on an RX 6800/6900/6950 was found for any engine.

These reports put the expected writing speed higher than the hand-over note's 10 to 25 tok/s: machines with one
16 GB card report 33 to 51. None of them is our machine.

Sources: github.com/ewhacc/tandem.cpp (and issue 3), itlab.cl/en/llama-cpp-b12191-vs-tandem-cpp-expert-cache-amd,
github.com/JustVugg/colibri, github.com/runmyai/tokenwing, github.com/Niko1221/Strata,
github.com/ggml-org/llama.cpp/pull/27742 (model support), pull/30966 (expert cache).

### 2.7 Streaming engines against plain llama.cpp when the model does not fit (second round, 18:40)

Short answer: **when part of the model is on the SSD, the streaming engines were measured about two to three and a
half times faster than plain llama.cpp for writing, and about ten times faster for reading prompts.** All numbers
are from other people's machines, mostly with NVIDIA cards.

Same machine, same file (tandem.cpp's own benchmark page): RTX 5070 Ti 16 GB, 32 GB of system memory, the 83.6 GB
IQ3_S file.

| Engine | Write, tok/s |
|---|---|
| Plain llama.cpp, automatic fit | 14.9 |
| Strata | 30.3 |
| tandem.cpp | 34.3 (a later build: 50.9 to 52.4) |

More measured points:

- tandem.cpp, same card with 64 GB of system memory: 74 to 76 tok/s with IQ3_S, and 46 to 50 with an IQ4_XS file
  (97.7 GB). So going from 64 to 32 GB of system memory cost tandem about a third of its speed, and Strata about
  two thirds (87 down to 30 to 35).
- Plain llama.cpp with a 106.6 GB file of what is almost surely this model (issue 29130; 32 GB of system memory,
  12 GB card, PCIe 4.0 SSD): 11.7 tok/s writing and 35 reading. It read only about 1.1 GB/s from the disk through
  memory mapping. A patch with direct reads got 4.1 to 4.9 GB/s and 14.4 writing / 117 to 140 reading; the patch
  was not merged. This fits our own SSD measurement (section 1.5).
- colibri: a 68 GB 2-bit file on 62 GB of system memory and a 24 GB card: 51.4 writing, 217 reading.
- TokenWing publishes no speeds at all.

Why they are faster:

- **Hot experts.** In colibri's measurements for this model, 26% of the experts cover 70% of the picks (57.7% in a
  separate session). Keeping those in memory removes most disk reads.
- **Reading ahead.** No number for this model. For another model with 512 experts, TokenWing predicted 75.7% of
  the chosen experts one layer ahead and 61.1% three layers ahead.
- **Prompt reading.** The trick is to pass the whole prompt through one layer at a time, so each expert is read
  once. tandem read a 15,700-token prompt in 51 to 54 seconds (about 300 tok/s) with 32 GB of system memory.

Tuning that was measured: direct reads (O_DIRECT) +65% on one machine but "can hurt" on others; a second SSD +37.5%
in colibri. tandem advises `--cache-ram 0`. Nothing measured was found for read-ahead, swap or huge pages.

DeepSeek V4.1 Flash 1017:

- 552B parameters plus 196B of lookup tables; 16B are active per written token (Qwen3.8-Flash-Next: 6B).
- Unsloth's files: 233 GB is a **1-bit** file. 2-bit is 300 to 335 GB, 3-bit 395 GB, 4-bit 501 GB.
- Closest measured run (tandem's page; our processor, 16 GB card, 64 GB of system memory, a 2-bit file): tandem
  10.4 to 14.2 tok/s, plain llama.cpp 7.4, Strata 5.7 to 10.4. colibri with the 1-bit file: 5.0 to 5.3 writing,
  31.8 reading.
- So it would run here at perhaps 6 to 10 tok/s with a streaming engine (the agent's estimate), but only as a 1-bit
  or 2-bit file. That is a far bigger loss of precision than the one we worry about with Qwen at 3 bits.

The agent's estimates for our machine (not measured; it took some speed off for the AMD card and the two different
cards): Qwen IQ4_XS with a streaming engine 20 to 35 tok/s, the 111 GB 4-bit file 15 to 25, plain llama.cpp with
a spilling file 10 to 14.

The big unknown for us: every one of these engines was measured on NVIDIA cards. No one documents an AMD and an
NVIDIA card together, and tandem's launcher is NVIDIA only.

Sources: github.com/ewhacc/tandem.cpp (docs/results.md, docs/tuning.md), github.com/ggml-org/llama.cpp issue 29130
and pull 25294, github.com/JustVugg/colibri (docs/tuning.md), github.com/runmyai/tokenwing (docs/how-it-works.md),
huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF, recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash.

### 2.8 TokenWing in detail (second round)

Short answer: **there is no ready-made TokenWing file of this model above 3.5 bits, but TokenWing can repack any
ordinary GGUF file, including the one we already have.** No speed number exists for a 4-bit file or for an AMD card.

The file format:

- A TokenWing model file is still a GGUF (`MODEL.tokenwing.gguf`). The difference: every tensor starts on a
  4,096-byte boundary, plus a few extra keys and checksums. Plain llama.cpp can open it too.
- The repo has a repack tool, `tokenwing-tools/experts/make_model_file.py`. It copies the weights byte for byte,
  so the quality does not change and the full-precision model is not needed. If the experts are spread over
  several split parts (ours are in parts 2 and 3), the parts must be merged first (`llama-gguf-split --merge`).
- Each step writes a full new copy. For a 120 GB file plan for 250 to 370 GB of free disk (the agent's estimate).
  We have 1.6 TB. No timing is published.
- An older route also exists: an index plus a separate `.experts` file beside an ordinary GGUF.

Files that exist in TokenWing format: only Grawnch's own quantization, at 2.26, under 2.5 and 3.5 bits (the 3.5-bit
one is 55.2 GB plus the 28.8 GB lookup table). Grawnch's files need a closed plugin (`libqfn_wv_plugin.so`).
Ordinary 4-bit and higher files that could be repacked: bartowski Q4_K_S 113 GB, Q4_K_M 120 GB, Q5_K_M 135 GB,
Q6_K 168 GB, Q8_0 188 GB, and the Unsloth files of section 2.1.

How it streams:

- It runs the routers of the next two layers early to predict which experts they will need.
- It reads with 8 threads straight from the drive (O_DIRECT). Experts that are really picked go first; wrong
  guesses are cancelled.
- System memory holds a pool of experts per layer; the most-used ones stay. Video memory holds either whole
  expert layers or a pool of the hottest experts.
- The card does attention, routing and prediction. **The processor computes the experts held in system memory**;
  the card computes the ones in video memory.
- Needs Linux 5.7 or newer, `vm.max_map_count` of at least 262144, and a file system with direct reads (XFS has
  them). Its fastest processor code needs AVX-512; our processor has AVX2 only and uses another path.
- It has a flag of its own for this model family, `--moe-stream-ple-late`.

Speeds for the 3.5-bit file (84 GB), all on NVIDIA cards:

| Machine | TokenWing, write | Note |
|---|---|---|
| RTX 5070 Ti laptop 12 GB, 32 GB memory (project, older build) | 32.1 (plain llama.cpp: 3.15) | prompt reading 259 against about 10 |
| RTX 5060 Ti 16 GB, 32 GB DDR4 (independent user, issue 25) | 12 to 16 with defaults, 22 to 25 tuned | `--moe-stream-vram-reserve 5GiB` |
| Publisher's card (Grawnch) | 19.5 cold, 25 to 26 with a 20 GiB memory pool | under 12 GB of video memory |

Our cards:

- The docs describe the card path for CUDA and ROCm only. Release 0.2.0 has a ROCm package "for RX 6000/7000/9000".
- Vulkan: a package exists, but in the one report (an integrated card, issue 20) the card-side expert pool was
  refused. No reply from the maintainers.
- Nothing about GTX 16xx cards, and nothing about an AMD and an NVIDIA card in one process.
- It does not say which llama.cpp version it is built on, so it is not known whether the fixes for this model from
  October and November are in it. Tool calling (`--jinja`) is not documented.

Data sent out: one record per day (a random install number, date, engine version, system, processor and card
names; no prompts, no model names), and a daily update check to runmyai.org. `DO_NOT_TRACK=1` stops both.

Maturity: two releases (18 and 21 November), 73 pull requests, three open issues, no reports of wrong output.

Sources: github.com/runmyai/tokenwing (README, docs/adding-a-model.md, how-it-works.md, hardware.md, settings.md,
building.md, issues 20 and 25, pull 73), huggingface.co/runmyai/Qwen3.8-Flash-Next-TokenWing,
huggingface.co/Grawnch/Qwen3.8-Flash-Next-WV-v5-3.5bpw-TokenWing, huggingface.co/bartowski/Qwen3.8-Flash-Next-GGUF.

### 2.9 Higher-precision files (second round)

"Without table" is the size that has to be in memory or streamed; the lookup table always stays on the SSD. Our
memory holds about 62 GB of weights (decimal GB, the same unit as the download sizes).

| Publisher and file | Download, GB | Without table, GB | Fits in memory? | Quality numbers |
|---|---|---|---|---|
| Unsloth UD-IQ3_XXS (ours) | 83.6 | 54.8 | yes | 85.4% / 0.165 |
| ISTA-DASLab GSQ-RCO IQ3_S | 83.6 | 54.8 | yes | LiveCodeBench 86.86 (full model 87.43 in the same test) |
| Unsloth UD-Q3_K_XL | 89.5 | 60.7 | just | 88.3% / 0.107 |
| Unsloth UD-IQ4_XS | 93.7 | 64.9 | about 3% over | 89.6% / 0.084 |
| Unsloth UD-Q4_K_XL | 111.3 | 82.5 | about 24% over | 92.3% / 0.047 |
| Unsloth UD-Q5_K_XL | 158.3 | about 104 | about 40% over | 93.7% / 0.030 |
| Unsloth Q8_0 | 188.2 | about 134 | more than half over | 94.1% / 0.027 |
| ISTA-DASLab "Coder" (half of the experts removed) | 58.4 | 29.6 | yes, mostly on the cards | SWE-bench Verified 79.2 (full model 82.8) |

The percentages are Unsloth's "same first choice as the full model"; the second number is the divergence.

What the numbers mean:

- **Unsloth's scale tops out at about 94%.** Their 5-bit, 6-bit and 8-bit files all reach about 94% and 0.027, so
  there is a floor in their test that the weights do not cause. Our file's 85.4% is against that ceiling, not
  against 100%. The 4-bit file (92.3%) is close to the ceiling; above 4 bits there is little left to gain.
- **No publisher gives coding scores per precision.** ISTA's LiveCodeBench numbers hardly change between their
  3-bit files and the full model. Unsloth publishes one point only: their 1-bit file scores DeepSWE 54.0 against
  58.7 for the full model.
- **The lookup table's precision matters for 4-bit files.** Measured by AesSedai on the same weights: a 4-bit file
  with a 4-bit table has a divergence of 0.043, with an 8-bit table 0.034. For a 3-bit file the gain is small
  (0.167 to 0.160). Unsloth offers the table alone at 8 bits: 54.4 GB, a separate file for `--ple`. It stays on
  the SSD, so it costs no memory. How exactly it replaces part 4 of a split file has to be tried.
- One user kept 3-bit experts but used 8-bit for everything else (about 5 GB) and saw fewer wrong claims; weak
  statistics.

User reports:

- UD-IQ4_XS finished a real task 17% faster than UD-IQ3_XXS and added no new bug, while IQ3_XXS "fixed one bug,
  broke another" (Unsloth discussion 112).
- The word-repeating fault is reported for UD-IQ3_XXS, and "sometimes" for UD-IQ4_XS (discussion 118).
- UD-IQ4_XS at 100K context: the thinking was replaced by unrelated text; workaround `preserve_thinking: false`
  (discussion 101).
- ISTA IQ3_S against UD-IQ4_XS: UD-IQ4_XS was better on tool-call text (Strata issue 6143).

The "Coder" build: keeps 256 of the 512 experts, chosen on coding and agent data. Only 29.6 GB without the table,
so it would run mostly on the cards and fast. But users report loops at about 50K context (the author confirms),
factual knowledge dropped by half in one test, and other languages break. Not for long agent sessions as it is.

ISTA's files are standard GGUF and run in stock llama.cpp. Official FP8 and NVIDIA's NVFP4 builds exist but only
for vLLM, not llama.cpp.

Sources: unsloth.ai/docs/models/qwen3.8-next, huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF (discussions 101,
112, 118), huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF and ...-Coder-GGUF,
huggingface.co/AesSedai/Qwen3.8-Flash-Next-GGUF, github.com/Niko1221/Strata/issues/6143.

## 3. Summary and plan

### 3.1 The research questions, answered

| Question | Answer | How sure |
|---|---|---|
| Is the 3-bit file good enough for coding? | Not known. About even with Inkling 2 Mini, with warning signs (2.1, 2.5). Only a test at home can tell. | Low |
| Which coding test? | Aider Polyglot through Harbor with OpenCode: 100 tasks, 10 to 17 hours for the slow model (2.2). | Medium; the recipe is untested |
| Does our llama.cpp support the model? | Yes, no update needed. Safest on the AMD card with Vulkan (2.3). | Medium to high |
| Is the lookup table read from disk on demand? | Yes, with `--load-mode mmap -lzm on`. Without them it can be loaded whole (1.2). | High (read in the source) |
| Where to put the experts? | Whole layers on the cards, the rest in system memory, no expert cache (2.4). | Medium |
| Is this file's format slow on the processor? | No measurement found. We have to measure it. | Unknown |
| How much memory does context cost? | About 0.9 GiB per 65K tokens (2.4). | Medium to high |
| Do tool calls and thinking work? | Settings are known and all flags exist in our build (2.5). | Medium |
| Is another engine better? | Only tandem.cpp is worth a test, after the stock baseline (2.6). | Medium |

### 3.2 What to expect

- Writing: about 12 to 24 tok/s with stock llama.cpp. tandem.cpp may be up to twice as fast (its author's numbers,
  on NVIDIA cards).
- Reading prompts: about 50 to 200 tok/s.
- For comparison, Inkling 2 Mini on this machine: 64 tok/s writing and about 590 reading at 196K context.
- So this model will be three to five times slower. It is only worth using if it codes clearly better than Inkling.

### 3.3 First test (about one hour; the Inkling server must be stopped for it)

1. **Load on the AMD card alone**, small context, automatic placement, no expert cache:
   `--device Vulkan0 -ngl all -c 8192 --load-mode mmap -lzm on --parallel 1 --jinja -t 6 -tb 20 -ub 512`.
   Read the log: where the layers and experts went, memory on the card, system memory (`free -g`), and whether any
   step runs on the processor that should not. Then measure reading and writing with `bench/bench.py`.
2. **Check that the output is sane**: a few prompts with the publisher's sampling and medium thinking, and one tool
   call. Watch for the word-repeating fault reported for this file.
3. **Add the NVIDIA card** (`CUDA0,Vulkan0` and `Vulkan0,CUDA0`). Watch for the load error reported on its
   generation. Measure again.
4. **Tune**: number of expert layers on the cards (`--n-cpu-moe`), threads, 8-bit context cache at 65K and 131K.
   Note the real free memory: it decides whether a bigger file can fit.
5. **Quick coding check** with 5 tasks, once the setup of section 2.2 is installed.

Not in the first test: the expert cache, ROCm, tandem.cpp, the long coding run.

### 3.4 Decisions for the owner

1. When the Inkling server may be stopped for the first test.
2. Which bigger file to download (see 3.5).
3. Installing the coding test (Harbor and a container tool) on the Mac or on the server.
4. Which streaming engine to try on the AMD card: TokenWing (ROCm package) or tandem.cpp (ROCm build by hand).

### 3.5 After the second round: higher precision and streaming engines

What changed:

- **Streaming engines are worth it.** Measured by others: two to three and a half times faster writing than plain
  llama.cpp when a model spills to the SSD, and about ten times faster prompt reading (2.7). Our SSD is fast
  enough: 4,300 MiB/s for expert-sized reads (1.5).
- **Nothing is proven on our cards.** Every number is from NVIDIA hardware. On the AMD card both engines need
  ROCm. Whether they can also use the NVIDIA card next to it is not documented anywhere.
- **TokenWing has no ready-made higher-precision file**, but its repack tool takes any ordinary GGUF, also the
  file we have (2.8). tandem.cpp reads ordinary GGUF files directly.
- **The 4-bit file is the real step up in quality** (2.9): 92.3% against 85.4% for ours, close to the ceiling of
  Unsloth's scale. With it, an 8-bit lookup table is worth adding.
- **DeepSeek V4.1 Flash is out.** At 4 bits it is a 501 GB file and would write at about 1 to 2 tok/s here (my
  estimate from the SSD speed). At 233 GB it is a 1-bit file.

Expected writing speed here (estimates; nothing measured on this machine):

| File | Plain llama.cpp | Streaming engine, if it works on our cards |
|---|---|---|
| Ours, 3-bit (fits) | 12 to 24 | perhaps 25 to 50 |
| UD-IQ4_XS (3% over) | a little less than the above | 20 to 35 |
| UD-Q4_K_XL, 4-bit (24% over) | about 10 to 14, prompt reading about 35 | 15 to 25 |

Recommended order:

1. **Baseline with the file we have** in stock llama.cpp (the first test of 3.3).
2. **Try a streaming engine with the same file**, on the AMD card through ROCm. tandem.cpp first (no repack, the
   best measured numbers, one user report on our card generation), then TokenWing (merge and repack our file,
   switch its data sending off). No download is needed for either. This step shows whether such an engine works
   on this machine at all.
3. **Download the 4-bit file** (Unsloth UD-Q4_K_XL, 111.3 GB, about 2.6 hours) and the 8-bit lookup table (54.4 GB,
   about 1.3 hours). The download can run during steps 1 and 2. If no streaming engine works here, the 4-bit file
   still runs in plain llama.cpp, only slowly; then UD-IQ4_XS (93.7 GB) is the fallback.
4. **Coding test** of the best setup against Inkling 2 Mini (2.2).
