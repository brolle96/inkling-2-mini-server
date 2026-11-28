# Hand-over: getting Qwen3.8-Flash-Next running

Written 2026-11-28 at the end of the Inkling 2 Mini session, for a new session that starts on this model.
Everything below was checked on the server on that date unless it says "from web research" or "estimate".

## 1. The task

Get **Qwen3.8-Flash-Next** running on the home AI server and find out how fast and how good it is there, compared
with Inkling 2 Mini. The owner's rule: Inkling 2 Mini is the minimum coding quality; a model that codes worse is not
of interest, however fast. Nothing has been tried with this model yet: it is downloaded and verified, not loaded once.

## 2. How to work with the owner

- Explain in simple English, short sentences. Give frequent, short status updates.
- Ask before decisions that are the owner's (downloads, anything permanent, changes to the daily server).
- Power use and heat do not matter on this machine, only speed. Full-performance mode is already on (see section 5).
- After every finished step: update `/ai/GUIDE.md` on the server, run `scripts/pull-from-server.sh`, append the
  numbers to `bench/results.md`, commit and push (`origin main`, private repository).
- Web research agents: Opus, medium effort, web only (no server access, no personal details in searches).
- Never print the API key file `/ai/models/api-keys.txt`. Keep the server's address, keys and model files out of git.
- The internet line gives about 12 MB/s: an 80 GB download takes about two hours.

## 3. The machine

| Part | Detail |
|---|---|
| Processor | Intel i5-14600KF, 6 fast + 8 small cores (logical CPUs 0–11 are the fast ones), AVX2, no AVX-512 |
| Memory | 46 GB DDR4-3200 (about 44 GB free for file cache), 7 GB swap |
| AMD card | Radeon RX 6950 XT, 16 GB (16,368 MiB usable), 576 GB/s memory speed. Device `Vulkan0`, or `ROCm0` in a ROCm build |
| NVIDIA card | GTX 1660 SUPER, 6 GB (5,758 MiB usable), slow slot (PCIe gen 3 x4). Device `CUDA0` |
| Disk | 2 TB NVMe, 1.6 TB free, XFS |
| System | Fedora 45, kernel 7.2, Mesa 26.2 (RADV), NVIDIA driver 620, CUDA 13.5, ROCm 7.2 |

Total 22 GB of video memory and 46 GB of system memory: **68 GB, less than the 83.6 GB model**. Part of the model has
to stay on the disk and be read when needed.

How to reach the server (address, SSH key name) is in Claude's memory for this project folder, entry
"AI server setup". It is deliberately not written in this repository.

## 4. The model files

Folder `/ai/models/Qwen3.8-Flash-Next-UD-IQ3_XXS/` (Unsloth, 3-bit "UD-IQ3_XXS"), all four parts match the
publisher's SHA-256 checksums (`expected.sha256.txt` in the folder).

| Part | Size | What is in it (read from the file headers) |
|---|---|---|
| `...-00001-of-00004.gguf` | 11 MB | Settings and vocabulary only, no weights. Give this file to `-m`; llama.cpp finds the others. |
| `...-00002-of-00004.gguf` | 49.9 GB | Expert weights of 43–44 layers (43.3 GB), all attention / state / shared-expert / router weights (about 4 GB), `output.weight` and `token_embd.weight` (497 MiB each) |
| `...-00003-of-00004.gguf` | 4.9 GB | Expert weights of the remaining 4–5 layers (4.6 GB) |
| `...-00004-of-00004.gguf` | 28.8 GB | One tensor, `per_layer_token_embd.weight` (160 x 320,001,536): a huge lookup table. Only a few rows are read per token, so it should stay on disk and be read on demand, never loaded whole. |

Model facts from the header:

- `general.architecture = qwen4exp` ("A Preview of the Qwen4 Architecture"), size label `512x56B`.
- 48 layers, width 2,560, context up to 262,144 tokens, vocabulary 248,320.
- **512 experts per layer, 10 used per token**, expert width 640, plus one shared expert per layer.
- Every fourth layer is a full-attention layer (`full_attention_interval = 4`); the others use a state-space
  ("ssm") block. Attention uses an indexer that picks the top 2,048 positions.
- Suggested sampling in the file: temperature 1.0, top-k 20, top-p 0.95. Chat template included (with reasoning).

The numbers that decide the plan:

- All expert weights together: **47.9 GB**. Everything else that must be fast: about **5 GB**.
- Per written token the model reads 10 of 512 experts in each of 48 layers: about **0.94 GB of expert weights per
  token** if nothing is cached on a card. That is the bottleneck to design around.
- The 5 GB of non-expert weights fit easily on the AMD card, leaving about 10 GB there (plus up to 5 GB on the NVIDIA
  card) for a cache of the most-used experts and for context memory.
- 47.9 GB of experts do not fit in 46 GB of system memory either, so the least-used experts will be read from the NVMe.

## 5. State of the server

- **Full-performance mode is on and starts at every boot** (`ai-perf-mode.service`, script `/ai/models/perf-mode`).
  Check with `/ai/models/perf-mode status` before measuring. Without it the AMD card's clock flips at random and
  speeds vary by 25%. (A real restart of the computer has not been tested yet; started by hand it works.)
- **Device names:** always `export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.x86_64.json` before running a
  llama.cpp binary by hand, so the AMD card is always `Vulkan0` and the NVIDIA card only `CUDA0`.
- **The daily server** (`/ai/models/run-server`, port 9931, presets in `/ai/models/models.ini`) is started by hand by
  the owner and was not running at the end of this session. Check that nothing is loaded on the cards before a test
  (`pgrep -af llama-server`, `nvidia-smi`).
- **Test convention:** a temporary server on `127.0.0.1:9941` on the server, started with `bench/start-test.sh`
  (piped over SSH). Note: that script was written for Inkling and passes `--load-mode none`, `-ctk q8_0 -ctv q8_0`,
  `-ngl all`, `--split-mode layer`. For this model the loading mode must stay memory-mapped: set `LOAD_MODE=mmap`
  (or `auto`) when calling it, or write a start command of your own.

## 6. Software that is already there

| Folder on the server | What |
|---|---|
| `/ai/llama.cpp` | Untouched upstream llama.cpp, commit `8e23278c7` (2026-11-27). Builds: `build-cuda-vulkan` (both cards), `build-cuda`, `build-vulkan`, `build-hip` (ROCm). Only `llama-server` is built there. |
| `/ai/llama.cpp-fusion` | The patched tree of the Inkling work (branch `test-loads4`): build `build-cuda-vulkan` with `llama-server` and `test-backend-ops`. Has `LLAMA_LAYER_DEVICES` (place single layers on a chosen card). |
| `/ai/llama.cpp-vkfix/build-dl` | Combined build (CUDA + ROCm + Vulkan in one program), older patch level. |

Checked: both `llama-server` binaries contain the model type name `qwen4exp`, so upstream llama.cpp at this commit
should know the architecture. Not checked: whether it actually loads and runs, and on which cards.

Flags in this llama.cpp that matter for this model (`llama-server --help`):

- `-cmoe`, `--cpu-moe`: keep all expert weights in system memory.
- `-ncmoe N`, `--n-cpu-moe N`: keep the experts of the first N layers in system memory.
- `--moe-cache-mib N`: a cache on the card, N MiB, for experts that are kept in system memory.
- `--moe-cache-cpu-share F`: share of cache misses the processor computes itself instead of uploading the expert.
- `-lm`, `--load-mode auto|mmap|mmap+mlock|...`: keep it memory-mapped here. This build has no `--mlock` flag.
- `-fit on|off`, `-ot` (place tensors by name pattern), `--reasoning-effort`, `--reasoning-budget`.
- `ccache` is installed; for builds set `CCACHE_BASEDIR=/ai` and `CCACHE_NOHASHDIR=true`.

## 7. Suggested first steps

1. Read `llama-server --help` for the exact meaning of the expert-cache flags above.
2. First load with the stock build, small context, experts in system memory, expert cache on the AMD card:
   `--device Vulkan0`, `-ngl all`, `-cmoe`, `--moe-cache-mib` around 8000, `-c 8192`, memory-mapped loading,
   `--jinja`. Watch `free -g`, the cards' memory and the log. Expect a slow first run while the file cache fills.
3. If Vulkan cannot run something for this model type, try `build-cuda` + the ROCm build, or the combined build
   (`--device CUDA0,ROCm0`). On this machine ROCm is fine for reading and slow for writing with Inkling; for this
   model nothing is known yet.
4. Measure with `bench/bench.py` (fixed prompt, read and write speed) and `bench/bench_chat.py` (chat-style tasks).
   Then vary: cache size, cache on both cards, `--moe-cache-cpu-share`, threads (`-t 6` = the fast cores).
5. Judge quality against Inkling 2 Mini on real coding tasks before spending time on speed. There is no coding-quality
   test in this project yet; one has to be chosen or written.

Expected speed, so nobody is surprised (estimates and web reports, not measured here): 10–25 tokens per second
writing. An independent report on 2x RTX 3060 with 31 GB of system memory got 6.5–17.

## 8. Other engines that were researched (web research, none tested here)

- **tandem.cpp**: a large patch on an October llama.cpp for CUDA/ROCm, aimed at exactly this kind of model.
- **TokenWing** (`runmyai/tokenwing`): keeps experts on the SSD and loads the ones it predicts. Needs its own
  84 GB file format, not this one. Its ROCm package names the RX 6000 series; its Vulkan path cannot use the card
  cache. It sends usage data unless `TOKENWING_NO_STATS=1` and `TOKENWING_NO_UPDATE_CHECK=1` are set.
- **colibri** (C + Vulkan) claims to run this model.
- Details and sources: `GUIDE.md`, section 6.8.

## 9. Where the rest is written down

- `GUIDE.md` (mirror of `/ai/GUIDE.md`): the server's setup, and section 6 with the whole Inkling work log.
- `bench/results.md`: every measurement. `bench/`: the test scripts. `patches/`: the llama.cpp changes.
- `server/perf-mode.sh`, `server/ai-perf-mode.service`: full-performance mode.
