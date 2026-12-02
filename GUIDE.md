# ai-server: llama.cpp GPU Inference Setup Guide

> Machine: `ai-server` (SSH alias) · Fedora 45 · Last updated: 2026-11-28 (see **§6 Performance Work Log** for the latest work)
>
> All llama.cpp flags in this guide were verified against **this** checkout (fresh clone,
> commit `8e23278c7`). Upstream references live in the repo: `docs/multi-gpu.md`,
> `docs/moe-cache.md`, `docs/build.md`, `docs/models.md`.

---

> **Device names (changed 2026-11-28).** Vulkan numbers the two cards in an order that can change between
> boots. To make it stable, show Vulkan only the AMD card's driver:
>
> ```bash
> export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.x86_64.json
> ```
>
> With that set, the AMD RX 6950 XT is always `Vulkan0` and the NVIDIA GTX 1660 SUPER is only `CUDA0`.
> `run-server` and the test scripts set it already; set it yourself when you run a llama.cpp binary by hand.
> Before this date the AMD card was called `Vulkan1`; older logs and the files in `bench/results.md` from the
> morning of 2026-11-28 still use that name.

## 1. Hardware & System Overview

| Component | Detail | Notes for llama.cpp |
|---|---|---|
| CPU | Intel Core i5-14600KF — 14 cores (6P+8E), 20 threads, up to 5.3 GHz | Strong CPU; OpenBLAS backend useful for offloaded layers / small models |
| RAM | 46 GB (+8 GB zram swap) | Plenty for mmap'ing large GGUFs and CPU inference |
| GPU 1 | **NVIDIA GeForce GTX 1660 SUPER** — 6 GB VRAM, Turing (sm_75 / compute 7.5) | CUDA backend. Small VRAM: good for KV-cache-heavy small models or as secondary device |
| GPU 2 | **AMD Radeon RX 6950 XT** — 16 GB VRAM, RDNA2 (**gfx1030**) | Primary compute card. Works via **HIP/ROCm** or **Vulkan** (RADV) |
| Disk | 1.8 TB NVMe, LVM, XFS — root LV **extended to full 1.9 TB** | Models live under `/ai` |
| OS | Fedora 45, kernel 7.2.11-300.fc45.x86_64 | Secure Boot **disabled** (no MOK signing needed for kernel modules) |

Total pooled VRAM (NVIDIA + AMD): **~22 GB**.

---

## 2. Installed Software Stack

### 2.1 NVIDIA driver (RPM Fusion)
- `akmod-nvidia` **620.73.04** + `xorg-x11-drv-nvidia-cuda` (userspace, incl. `nvidia-smi`)
- Kernel module auto-rebuilds via **akmods** on kernel updates
- `nouveau` blacklisted: `/etc/modprobe.d/blacklist-nouveau.conf` + regenerated initramfs
- Verified: `nvidia-smi` OK, survives reboot

> If a future kernel boots without NVIDIA: `sudo akmods && sudo dracut --force && reboot`.

### 2.2 CUDA Toolkit 13.5
- Installed from **local repo RPM** `cuda-repo-fedora44-13-5-local` (matches driver's CUDA 13.5 UMD)
- Location: `/usr/local/cuda-13.5`, symlinks `/usr/local/cuda` and `/ai/cuda`
- `nvcc` on PATH via `/etc/profile.d/cuda.sh`
- Verified with a device-query test binary: `GTX 1660 SUPER, sm_75, 5758 MB`

> Pitfall history: `rpm -i` of the repo RPM fails with `NOKEY` (GPG key not imported).
> Use `sudo dnf install ./cuda-repo-*.rpm` instead — it tolerates the skipped check.

### 2.3 ROCm / HIP 7.2 (native Fedora packages — no amdgpu-install hack)
- `rocm-hip-devel`, `hipcc` (clang 22 ROCm), `hipblas-devel`, `rocblas-devel`, `rocminfo`, `rocm-smi`
- HIP lives in `/usr` (NOT `/opt/rocm` like AMD's installer) → build with `-DROCM_PATH=/usr`
- `/etc/profile.d/rocm.sh`:
  ```bash
  export HIPCC_COMPILE_FLAGS_APPEND="-O3 --offload-arch=gfx1030"
  export HIPCC_LINK_FLAGS_APPEND="-lamdhip64"
  export HIP_PATH=/usr
  ```
- Verified: test binary reports `RX 6950 XT (16368 MB, gfx1030)`; `rocminfo` sees the gfx1030 agent

> Fedora quirk: `hipcc` does **not** link `-lamdhip64` automatically (the profile script fixes
> manual compiles; llama.cpp's CMake links explicitly so builds are unaffected).

### 2.4 Vulkan
- Distro drivers: RADV (Mesa) for AMD, NVIDIA's Vulkan driver
- Build deps: `vulkan-headers`, `vulkan-loader-devel`, `vulkan-tools`, `glslc` (shaderc),
  `glslang` (glslangValidator), `spirv-headers-devel`, `spirv-tools-devel`
- Verified: `vulkaninfo --summary` lists both GPUs

> Pitfall history: cmake configure fails with "SPIRV-Headers not found" unless
> `spirv-headers-devel` + `glslang` are installed. On Fedora the SPIRV-Headers cmake config
> lives in `/usr/share/cmake/SPIRV-Headers`.

### 2.5 CPU toolchain
- gcc/g++ **16.2.1**, cmake **4.3.0**, make, git
- `openblas-devel` → GGML_BLAS backend
- **ccache 4.13.6** — wired into the build automatically (cmake picks it up via
  `/usr/lib64/ccache`); first build populated the cache (490 objects), rebuilds after
  `git pull`/reconfigure are dramatically faster

### 2.6 Infrastructure fixes done along the way
- **LVM**: root LV extended 15 GB → 1.82 TiB online (`lvextend -l +100%FREE` + `xfs_growfs /`).
  A transient `df` mis-report right after growfs is normal.
- **zstd/libzstd skew**: `zstd` 1.5.7 binary vs `libzstd` 1.6.0 broke `dracut`; fixed by
  `dnf update zstd`. (This silently breaks initramfs regeneration for kernel updates — watch for it.)

---

## 3. llama.cpp Builds

Repo: `/ai/llama.cpp` (commit `8e23278c7` at build time).
Build script: `/ai/build-all.sh`, log: `/ai/build-all.log`.

### 3.1 The four variants

| Build dir | Backends | Devices seen | Use case |
|---|---|---|---|
| `build-cuda-vulkan` | CUDA + Vulkan + BLAS | `CUDA0` (1660S), `Vulkan0` (6950 XT), BLAS | **Both GPUs, one model** (~22 GB pooled) |
| `build-cuda` | CUDA + BLAS | `CUDA0` (1660S) | NVIDIA-only benchmarking / dedicated NVIDIA serving |
| `build-vulkan` | Vulkan + BLAS | `Vulkan0` (6950 XT) | AMD-only via Vulkan (simplest AMD path) |
| `build-hip` | HIP + BLAS | `ROCm0` (6950 XT) | AMD-only via ROCm (note: lists as **ROCm0**) |

Binaries: `<build-dir>/bin/llama-server` (also `llama-cli`, etc. if you add `--target` or build all).

### 3.2 Why there is no single CUDA+HIP build

> **Update 2026-11-28:** this applies to *static* builds only. A dynamic-backend build
> (`-DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON`) loads CUDA and HIP together; see §6.3.

llama.cpp's HIP backend **reuses the ggml-cuda sources** (hipified) and defines `GGML_USE_CUDA`
itself. Both `libggml-cuda.a` and `libggml-hip.a` therefore export the same symbol
`ggml_backend_cuda_reg`, and the *static* backend registration in `ggml-backend-reg.cpp` only
has a `GGML_USE_CUDA` path (HIP is otherwise registered only via the dynamic loader, which is
inactive with `BUILD_SHARED_LIBS=OFF`). Result: in one static binary the linker picks the real
CUDA backend and the AMD card disappears. Hence: **CUDA+Vulkan** for the pooled-VRAM single
binary, or separate per-GPU builds.

### 3.3 Build commands (what build-all.sh runs)

```bash
cd /ai/llama.cpp
source /etc/profile.d/cuda.sh /etc/profile.d/rocm.sh

COMMON="-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
        -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=OpenBLAS"

# 1) CUDA + Vulkan  → both GPUs in one binary
cmake -B build-cuda-vulkan $COMMON \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DGGML_VULKAN=ON
cmake --build build-cuda-vulkan --config Release -j20 --target llama-server

# 2) CUDA only      → NVIDIA
cmake -B build-cuda $COMMON \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build-cuda --config Release -j20 --target llama-server

# 3) Vulkan only    → both GPUs via Vulkan
cmake -B build-vulkan $COMMON -DGGML_VULKAN=ON
cmake --build build-vulkan --config Release -j20 --target llama-server

# 4) HIP only       → AMD via ROCm
cmake -B build-hip $COMMON \
  -DGGML_HIP=ON -DROCM_PATH=/usr -DCMAKE_HIP_ARCHITECTURES=gfx1030
cmake --build build-hip --config Release -j20 --target llama-server
```

### 3.4 Build options explained against this hardware

| Option | Value here | Why |
|---|---|---|
| `CMAKE_BUILD_TYPE=Release` | Release | `-O3 -DNDEBUG`; inference performance depends on it |
| `BUILD_SHARED_LIBS=OFF` | OFF | Static binaries: self-contained, no LD_LIBRARY_PATH games; required for the static backend registration to work as described above |
| `GGML_CUDA=ON` | ON | Enables NVIDIA backend |
| `CMAKE_CUDA_ARCHITECTURES=75` | **75** | GTX 1660 SUPER = Turing = compute capability **7.5**. Compiling ONLY for sm_75 (instead of the CUDA default multi-arch fat binary) cuts build time and binary size massively. If you ever change the NVIDIA card, update this (`nvidia-smi --query-gpu=compute_cap --format=csv`) |
| `GGML_HIP=ON` | ON (build-hip) | Enables AMD ROCm backend |
| `ROCM_PATH=/usr` | /usr | Fedora packages ROCm into `/usr`, not AMD's usual `/opt/rocm` |
| `CMAKE_HIP_ARCHITECTURES=gfx1030` | **gfx1030** | RX 6950 XT = Navi 21 = **gfx1030**. Restricting to it avoids compiling kernels for every AMD arch (huge time saver). Verify with `rocminfo | grep gfx` |
| `GGML_VULKAN=ON` | ON (2 builds) | Vulkan backend; the only way to reach BOTH GPUs from one static binary. No arch flag needed — shaders compile to SPIR-V, driver JITs at runtime |
| `GGML_BLAS=ON` + `GGML_BLAS_VENDOR=OpenBLAS` | ON | CPU matrix-multiply acceleration via OpenBLAS; benefits CPU-offloaded layers and CPU-only runs on the 14-core i5 |
| `GGML_CUDA_FA_QUANTS` | *(default)* | Default already includes **q8_0-q8_0** (plus q4_0, f16, bf16, f8_e4m3 pairs). Same list controls the hipified FlashAttention kernels in the HIP build. Only change it for asymmetric KV types (e.g. `q8_0-q4_0`), else those combos fall back to f16-f16 FA kernels with a warning |
| `-j20` | 20 | Matches the 20 hardware threads |

**Q8_0 needs no build flags at all** — model weights Q8_0 is always compiled in, and Q8_0
KV-cache is a *runtime* choice (`-ctk q8_0 -ctv q8_0`, see below).

---

## 4. Running llama.cpp

### 4.1 Primary use case: one model across both GPUs (~22 GB)

Use `build-cuda-vulkan` and **pin devices explicitly**:

```bash
/ai/llama.cpp/build-cuda-vulkan/bin/llama-server \
  -m /ai/models/your-model-q8_0.gguf \
  --device CUDA0 --device Vulkan0 \
  -ngl 99 -sm layer \
  -ctk q8_0 -ctv q8_0 -fa on \
  -c 8192 --host 0.0.0.0 --port 8080
```

- `--device CUDA0,Vulkan0` — NVIDIA via CUDA (fastest path for it) + AMD via Vulkan.
  **Important**: Vulkan also sees the NVIDIA card (`Vulkan0`); without pinning, the same
  physical GPU would be double-booked and thrash.
- `-ngl all` (or `999`) — offload as much as possible to the GPUs; `auto` is the default.
- `-sm layer` — **pipeline parallelism**: each GPU holds a contiguous slice of layers and the
  KV cache of layer *l* lives on the GPU that owns layer *l*. This is the default and the only
  sensible choice here:
  - `-sm tensor` is **experimental** and **not implemented for MoE architectures** (your
    35B-A3B is MoE) → it would fail with *"LLAMA_SPLIT_MODE_TENSOR not implemented for
    architecture '...'".*
  - `-sm row` is deprecated and superseded by `tensor`.
  - `-sm none` confines the model to one GPU (`--main-gpu`).
- `--fit` is **on by default**: unset args are auto-fitted to device memory.
- `-ts/--tensor-split` (e.g. `3,1`) overrides the automatic proportional-to-free-memory
  split; values follow the order of `--device`.
- Cross-GPU splits cost PCIe hops between the cards — expect sub-linear scaling.
  **If a model fits in the AMD's 16 GB alone, single-GPU is usually faster.**

### 4.2 Q8_0 KV-cache (your planned config)

```
-ctk q8_0 -ctv q8_0     # quantize Key/Value cache to Q8_0 (halves KV memory, ~0.5–1% quality loss)
-fa on                  # FlashAttention (default: auto) — required for quantized-KV benefit
```

Applies per run, not per build. The q8_0-q8_0 FA kernels are compiled in (see §3.4).

### 4.3 The router: service `ai-router` (since 2 Dec 2026)

Every model is served by one program: llama.cpp's `llama-server` in **router mode on port 9931**, started at every
boot by the systemd service `ai-router` (`/etc/systemd/system/ai-router.service`, which runs `/ai/models/run-server`).
It reads the menu `/ai/models/models.ini`, starts the model a request names (`"model": "..."`), and first stops the
loaded one (one model at a time, `--models-max 1`). Each menu entry names the program that starts it
(`engine = /ai/engines/<starter>`, our router patch 12), so the fast builds and TokenWing run through it too.
How it was built and tested: §6.0e.

```bash
ai                  # is the router running, which model is loaded, how full the cards are
ai list             # the menu: names, short names, which one is loaded
ai load deepseek    # load a model now (full or short name)
ai unload           # free the cards; the router keeps running
ai reload           # read models.ini again after an edit
ai off | ai on | ai restart
ai log              # journalctl -u ai-router (the router's and the model's output)
```

| Piece | Where |
|---|---|
| Router program | `/ai/llama.cpp-router/build-cuda-vulkan-nomma/bin/llama-server`: git worktree on branch `router-engines` (= `test-loads5` + patch 12), built by `/ai/llama.cpp-router/build_router.sh` |
| Start script | `/ai/models/run-server`. By hand only after `ai off` (same port). A test router next to the daily one: `PORT=9941 PRESET=/path/menu.ini /ai/models/run-server` |
| Menu | `/ai/models/models.ini`: one entry per model or set-up; the file's header explains the format |
| Starters | `/ai/engines/llama-fast` (patched llama.cpp, Inkling's build: Inkling, Qwen 3.6, Ornith), `llama-plain` (stock llama.cpp: for trying new models), `tokenwing` (TokenWing; its settings in `/ai/engines/flags/<set>.txt`), shared code in `common.sh` |
| Old single-card modes | `./run-server cuda \| vulkan \| hip`: the stock router with the old menu `/ai/models/models-legacy.ini` (the stock router cannot read the new menu) |
| Launchers | `inkling-196k`, `qwen-tokenwing`, `deepseek-tokenwing` still work for tests (`PORT=9942 HOST=127.0.0.1 ...`), but only while the router has no model loaded (`ai unload`) |

Notes:
- **Router settings reach every model.** `arg.cpp` applies the router's command line after the menu's values and
  passes it to every model it starts. `run-server` therefore passes only `--host`, `--port`, `--models-max`; model
  settings live in the menu (`[*]` holds only `parallel = 1`, which every model uses).
- Without help, the **NVIDIA card would appear twice** (once as `CUDA0`, once as a Vulkan device), and the
  order of the Vulkan devices changes between boots. `run-server` and the llama starters therefore set
  `VK_DRIVER_FILES` so that only the AMD card is a Vulkan device (see the device-name note at the top of this guide).
- **Auth**: the API key lives in `/ai/models/api-keys.txt` and is exported as
  `LLAMA_API_KEY` — the router does **not** forward `--api-key-file` to the per-model child
  servers, only the environment is inherited. Do not also pass `--api-key-file` (both
  handlers append, so keys would accumulate instead of being replaced).
- **stdout of a model process is the router's command channel** (`cmd_child_to_router:state:...`): a starter may
  only write to stderr, and ends with `exec`.
- Clients: anything on the home network, plain HTTP, `Authorization: Bearer <key>` (or `X-Api-Key`); without the
  key only `/health` and the web page answer. The firewall (zone FedoraServer) lets in 9931, SSH and Cockpit (9090).

### 4.4 Per-GPU benchmarks

```bash
# AMD via HIP
/ai/llama.cpp/build-hip/bin/llama-server -m model.gguf -ngl all --device ROCm0 ...
# AMD via Vulkan
/ai/llama.cpp/build-vulkan/bin/llama-server -m model.gguf --device Vulkan0 -ngl all ...
# NVIDIA only
/ai/llama.cpp/build-cuda/bin/llama-server -m model.gguf -ngl all --device CUDA0 ...
```

Worth testing: for RDNA2, Vulkan has recently been as fast or faster than HIP in llama.cpp —
benchmark both on your actual models and keep the winner as the daily driver.

### 4.5 The `--cpu-moe` setup used by the presets

> **Superseded 2026-11-28:** the presets in `models.ini` no longer set `cmoe` or `moe-cache-*`
> (measured to halve speed on the Qwen models; see the header of `models.ini`). Kept for reference.

The presets set `cmoe = on` (`--cpu-moe`): the MoE **expert weights stay in host RAM** and
only the attention/shared parts are offloaded. That is why the VRAM figures stay modest:

| Mode | Model buffer on GPU | MoE cache on GPU |
|---|---|---|
| default (CUDA+Vulkan) | layers 0–10 → CUDA0, 11+ → Vulkan0 | CUDA0 511 MiB + Vulkan0 1486 MiB |
| `vulkan` (AMD only) | Vulkan0 1921 MiB | Vulkan0 1999 MiB |
| `hip` (AMD only) | ROCm0 1921 MiB | ROCm0 1999 MiB |

`--moe-cache-mib 2000` caches the hottest experts in device memory (split among the GPUs
like the layers); `--moe-cache-cpu-share 0.95` computes 95 % of cache misses on the CPU
instead of uploading them (faster when host RAM reads beat PCIe uploads).
`docs/moe-cache.md` ships `scripts/moe-cache-tune.py` to tune these two numbers empirically.

> **Correction 2026-11-28:** the claim below is wrong. `mem_info_vram_used` does show Vulkan (RADV)
> allocations while the card is awake. It read low because the card had runtime-suspended and moved its
> VRAM contents into system RAM (see §6.9).
>
> Monitoring note: `rocm-smi` shows AMD VRAM for the **HIP** path (34 % used), but the
> **Vulkan** path is not reflected in `rocm-smi` nor in
> `/sys/class/drm/card1/device/mem_info_vram_used` (RADV allocations are not accounted
> there). Use llama.cpp's own `-lv 4`/`-lv 5` output (`<dev> model buffer size`,
> `<dev> MoE cache size`) to confirm placement.

---

## 5. Maintenance Cheat Sheet

| Task | Command |
|---|---|
| Router: status, switch model | `ai`, `ai list`, `ai load NAME`, `ai unload` (§4.3) |
| Router: log, restart | `ai log`, `ai restart` (= `journalctl -u ai-router`, `systemctl restart ai-router`) |
| Add a model | copy an entry in `/ai/models/models.ini`, change name/alias/model, `ai reload`; on the Mac `scripts/sync-opencode-models.py` |
| Update llama.cpp & rebuild | `cd /ai/llama.cpp && git pull && /ai/build-all.sh` (ccache makes this fast) |
| NVIDIA driver after kernel update | usually automatic (akmods); else `sudo akmods && sudo dracut --force && reboot` |
| Check NVIDIA | `nvidia-smi` |
| Check AMD | `rocm-smi` · `rocminfo \| grep gfx` |
| Check Vulkan devices | `vulkaninfo --summary` |
| ccache stats | `ccache -s` |
| CUDA version | `/usr/local/cuda/bin/nvcc --version` (13.5) |

### Known pitfalls on this box (all currently fixed)
1. `dracut` fails if `zstd` binary and `libzstd` versions diverge → keep `zstd` updated.
2. `rpm -i` of NVIDIA's CUDA repo RPM fails with `NOKEY` → install it with `dnf`.
3. Fedora `hipcc` needs `-lamdhip64` (handled by `/etc/profile.d/rocm.sh`).
4. CUDA+HIP cannot coexist in one **static** llama-server binary (§3.2).
5. Vulkan builds need `spirv-headers-devel` + `glslang` beyond the obvious vulkan packages.

---

## 6. Performance Work Log

> This section is the running record of tuning work on this box. Newest status first, then the details.
> **Newest: §6.0e (2 Dec 2026): one router for every model, started at boot (service `ai-router`). Built, tested and
> then removed from the server again the same day at the owner's request: the owner installs it from this branch.**
> All speeds are tokens per second: **read** = taking in the prompt, **write** = producing text.
> Raw numbers and the test scripts live in the project folder on the Mac (`bench/results.md`, `bench/bench.py`,
> `bench/bench_chat.py`, `bench/start-test.sh`).

### 6.0 Where we stopped (2026-11-28) and how to continue

The Inkling 2 Mini tuning work was **parked** on the night of 2026-11-28. This section is the hand-over: read it
first. The project folder on the Mac (git, private GitHub repository) has the same text in `GUIDE.md`, all numbers in
`bench/results.md`, the llama.cpp changes in `patches/` and the test tools in `bench/`.

**Best configuration found** (a test build; the daily server is not changed):

```bash
/ai/models/perf-mode status
```

```bash
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.x86_64.json
```

```bash
LLAMA_LAYER_DEVICES=18-22:CUDA0 /ai/llama.cpp-fusion/build-cuda-vulkan/bin/llama-server \
  -m /ai/models/Inkling-2-Mini-UD-Q4_K_M.gguf --device CUDA0,Vulkan0 -ts 0,49 -ngl all --split-mode layer \
  -c 196608 -ctk q8_0 -ctv q8_0 -fa on --load-mode none -t 6 -tb 20 -b 512 -ub 512 --jinja --parallel 1
```

Add `--host`, `--port` and the API key as needed. What it does: layers 18–22 run on the NVIDIA card, everything else
(including all four full-attention layers) on the AMD card.

**The same as one command** (added 2026-11-28 so it can be used from OpenCode):

```bash
/ai/models/inkling-196k start
```

```bash
/ai/models/inkling-196k stop
```

```bash
/ai/models/inkling-196k status
```

It serves this one model on the daily port 9931 under the name `Inkling-2-Mini`, with the same API key as
`run-server`, so OpenCode and other clients set up for the daily server work unchanged. It is not the router:
whatever model name a client asks for, Inkling answers. It cannot run at the same time as `run-server` (same port,
same cards): stop one before starting the other. It switches full-performance mode on if needed. Log:
`/ai/models/inkling-196k.log`. Checked 2026-11-28: reachable from the Mac, requests without the key are refused,
a chat answer wrote at 64.6 tok/s, and a tool call was returned correctly.

**Reading tuned on 2026-11-29 (18:15): 580 -> 820 tok/s on a short prompt, 326 -> 507 with 103,000 tokens.**
`inkling-196k` now starts the build `/ai/llama.cpp-fusion/build-cuda-vulkan-nomma` (branch `test-loads5`,
patches 11 to 13 in `patches/`): the GTX 1660 no longer runs tensor-core kernels it has no hardware for (build
flags `-DCMAKE_CUDA_FLAGS=-DGGML_CUDA_NO_TURING_MMA -DGGML_CUDA_FORCE_MMQ=ON`; `build_nomma.sh` in that tree
builds it), the batched expert step skips empty columns, and the prompt's attention uses tile settings measured
for this card. Writing is unchanged (64 tok/s short, 62 after 14,700 tokens, 50 to 52 with 103,000 loaded): its
large steps run at 63 to 97% of the AMD card's memory speed. Numbers, the 25 attention settings tried and the
accuracy check: `bench/results.md`, section of 29 Nov 17:00. `build-cuda-vulkan` is the build before these
changes (`BIN=... inkling-196k start` runs it). The table and command below are the state of 28 Nov.

**The uncensored Inkling 2 Mini (added 2026-11-29 17:00)** runs with the same script:

```bash
/ai/models/inkling-196k start uncensored
```

It serves Inkling 2 Mini Heretic (JoaoZaokk, UD-Q4_K_M) under the name `Inkling-2-Mini-Uncensored`; OpenCode on
the Mac lists it as `llama/Inkling-2-Mini-Uncensored`. `start` without a word is the normal model; `stop` and
`status` are the same for both. Same speed and memory as the normal model (818 to 828 read, 64 write at 196K with the tuned build).
The download (`Inkling-2-Mini-Heretic-UD-Q4_K_M.gguf`) does not load in llama.cpp: it was written in another
layout (`inkling2`, 48 blocks). `/ai/models/inkling2-to-loop-layout.py` rewrites it without changing a weight
into `Inkling-2-Mini-Heretic-UD-Q4_K_M.loop.gguf`, the file that runs; its `--check` mode proves the result has
the normal file's header and layout and differs in exactly 31 weight tensors. Checked: tool call, two coding
tasks and a sum correct; it answers two test questions the normal model refuses. Details: `bench/results.md`,
section of 29 Nov 16:45.

| | Read | Write | Memory |
|---|---|---|---|
| Short prompt (2,330 tokens) | 590 | **65** | NVIDIA 3.8 GB, AMD 15.9 GB |
| 100,000 tokens already loaded | 336 | **52.6** | NVIDIA 3.9 GB, AMD 16.0 GB |
| Original setup, for comparison | 65 | 14 | |

**How we got from 14 to 65** (each step is described further down):

1. Experts back on the card: upstream fix PR #29791 (14 → 41).
2. Merged small steps on Vulkan: upstream PRs #33116 and #32957 plus our patches 1 and 2 (→ 67 on the AMD card alone).
3. Full-performance mode, §6.4a: the AMD card's clock was flipping between a slow and a fast gear (48 ↔ 62 at 196K).
4. Faster shaders for the depth mix and the norm, our patches 3 and 4 (60.4 → 64.3 at 196K); expert step setting,
   patch 5 (→ 64.8).
5. Layers placed by hand, our patch 6: no full-attention layer on the slow NVIDIA card (+15% writing at long context).

**State of the machine when we stopped:**

- Full-performance mode is on, and a boot service switches it on at every start (`ai-perf-mode.service`). The service
  works when started by hand, and it came on by itself at the real restart of 2026-11-28 23:46
  (`journalctl -b -u ai-perf-mode`).
- All model downloads finished on 29 Nov 17:22 with every checksum OK. At the owner's order the download scripts
  were then removed from the server (`queue-*.sh`, `downloads-at-boot.sh`, the old `fetch-parts.sh` of the 3-bit
  folder) and the boot service `model-downloads.service` was disabled and deleted. Exact copies are in the
  project's `server/` folder; the logs `/ai/models/queue-*.log` are kept.
- Downloaded 29 Nov 18:08, checksum OK (owner's choice): the uncensored Qwen3.8-27B (`RVN-Q4_K_M-multilingual.gguf`
  from `0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF`, 16.55 GB) as
  `/ai/models/Qwen3.8-27B-Heretic-RVN-Q4_K_M-multilingual.gguf`. Not tested yet. Its download script was removed
  afterwards (copy `server/queue-qwen27b-heretic.sh`, log `queue-qwen27b-heretic.log` kept).
- The test server (port 9941) is stopped. The daily server (`run-server`, port 9931) was not running; the owner
  starts it by hand. It still uses the stock build and the old presets (Inkling there writes at ~14 tok/s).
- At the owner's request the optimized build was started with `/ai/models/inkling-196k start` on port 9931 on the
  evening of 2026-11-28, to try it from OpenCode. It keeps running until it is stopped or the computer restarts.
- `/ai/llama.cpp-fusion` is on branch `test-loads4`, commit `40b12a5e3`, nothing uncommitted: upstream `8e23278c7` +
  four upstream pull requests + our six patches. `bin/llama-server` is built from it. `bin/llama-server.ref` is the
  build from before our patches 3–6 (for comparisons). `scripts/make-llama-tree.sh` in the project rebuilds the
  same tree from `patches/`.
- Model files not yet tried: `/ai/models/Inkling-2-Mini-NVFP4.gguf` (native-format Inkling, for a quality
  comparison) and `/ai/models/Qwen3.8-Flash-Next-UD-IQ3_XXS/` (see `docs/next-session-qwen3.8-flash-next.md` in the
  project folder).

**Rules for measuring** (learned the hard way):

- `perf-mode status` must show the AMD level `manual`. Results from before the evening of 2026-11-28 were taken while
  the clock was flipping; trust only their big steps.
- Nothing else may be loaded on the cards. Use `bench/start-test.sh` and `bench/bench.py`; three or more runs.
- A step that looks faster on its own (`bench/profile-steps.sh`) does not always make the whole token faster.
  Always confirm with the whole-model test.
- New shaders change rounding, and the written text then parts at near-ties. Judge with `bench/probe_tokens.py` +
  `bench/compare_probes.py` on several prompts, and run `test-backend-ops` (list in `patches/README.md`).

**What to do next, most useful first:**

1. **Decide about daily use** (the owner's decision, asked but not answered): make the patched build and this layout
   a preset. `LLAMA_LAYER_DEVICES` is an environment variable, and the router gives all presets the same
   environment, so it either needs to become a command-line flag or Inkling needs its own start script. The owner
   wants switchable presets: context size, draft model on or off.
2. ~~**Restart the computer once** and check `systemctl status ai-perf-mode` and `perf-mode status`.~~ Done: the
   restart of 2026-11-28 23:46 switched it on by itself.
3. **Measure the best layout further:** context almost full (the old layout gave 200 read / 34.9 write with 189,865
   tokens loaded); 262K context; the draft model on the 1.9 GB that is now free on the NVIDIA card.
4. **More speed on Vulkan.** One written token on the AMD card alone is 13.5 ms: expert matmuls 4.2 ms (they reach
   65–78% of the card's memory speed: the largest single target), 8-bit matmuls 3.0 ms (already near the limit),
   output layer 0.9 ms, and about 2,300 small launches at about 2 µs each. Small steps are at their floor, so only
   **merging** them helps. Candidates with their size: bias table (pad + matmul + subtract, 8.6 µs x 48), depth mix
   with the copy that follows it (2.1 µs x 64), sigmoid with multiply (2 µs x 48), K and V short convolutions as
   one launch (2.2 µs x 48). For prompt reading: an integer NVFP4 shader (experts are 40% of reading time).
5. **ROCm** is not the way for writing here (43.6 against 74.3 on the AMD card alone, §6.5). The fork
   `Makdok/llama.cpp-inkling2-amd` could be tried on the AMD card alone in about half a day; our estimate is no gain
   over Vulkan (§6.8).
6. **Quality:** compare the native-format Inkling file with the current one. A coding-quality test still has to be
   chosen or written.
7. **OpenCode settings** for long sessions: prompt cache (`-cms 2048`, `--cache-ram 16384`), a helper slot for
   titles and summaries. Not started.
8. **Qwen3.8-Flash-Next:** running on TokenWing since 28 Nov, state and next steps in **§6.0a**. Older hand-over file: `docs/next-session-qwen3.8-flash-next.md`. Research before the first load (what is in the file, llama.cpp support, quality of the 3-bit file, coding test, first test plan): `docs/qwen3.8-flash-next-research.md`.

**Tried and dropped** (so nobody repeats it): large work groups for the matrix shaders; more rows per group for the
8-bit matrix shaders; `vec4` loop-controller shaders (step 10% faster, whole token unchanged); five layers on the
NVIDIA card with the split alone at 196K (fits only with `-ub 256`, 128 MiB to spare); the output layer on the NVIDIA
card (60.4); layers 18–21 only on the NVIDIA card (AMD card overflows); `power_dpm_force_performance_level = high`
(does not hold the clock); processor governor (no effect); ROCm at 196K (out of memory).

### 6.0a Qwen3.8-Flash-Next on TokenWing: where we stopped (2026-11-29)

**State of 30 Nov: §6.0c.** The uncensored 4-bit file is prepared and is what `/ai/models/qwen-tokenwing start` serves
(the start script works again); the text below is the state of 29 Nov 09:45.

The Qwen3.8-Flash-Next speed work was **stopped on 2026-11-29 at 09:45** at the owner's word ("only the 4-bit file
is of interest"). All numbers are in `bench/results.md` (sections of 28 and 29 Nov), our engine changes in
`patches/tokenwing/` (README there lists them with their switches).

**What exists on the server**

| Thing | Where | State |
|---|---|---|
| Engine | `/ai/tokenwing` (TokenWing commit `2397632` + our patches 1 to 5, not committed there) | Builds: `build-dl-noomp` (**use this one**: both cards, no OpenMP), `build-dl`, `build-hip` (AMD only, has the tools), `build-vulkan` (slow) |
| 3-bit file (Unsloth UD-IQ3_XXS) | `/ai/models/Qwen3.8-Flash-Next-UD-IQ3_XXS/…tokenwing.gguf` | Works, 30.7 tok/s (8K, short test) |
| Uncensored IQ4_XS (AtomicChat, 3.86 bits on average) | `/ai/models/Qwen3.8-Flash-Next-Uncensored-IQ4_XS-tokenwing/` (2 files, repacked 29 Nov, bytes checked) | Works, 27 to 30 tok/s (table below). Its experts are 2- to 4-bit (gate and up IQ2_XS, down IQ4_NL): closer to the 3-bit file than to a 4-bit one |
| 4-bit file (Unsloth UD-Q4_K_XL) | deleted on 29 Nov (§6.1) | Best measured before: 26.0 (8K), 22.9 to 23.1 (196K), 17 to 20 with fresh prompts |
| Uncensored 4-bit (mrfakename, same experts as UD-Q4_K_XL) | downloading into `/ai/models/Qwen3.8-Flash-Next-Abliterated-UD-Q4_K_XL/` (§6.1) | **The file of interest.** Needs the preparation below before TokenWing can load it |
| 8-bit lookup table | `/ai/models/Qwen3.8-Flash-Next-engram/` | Kept; fits any file whose lookup table is Unsloth's unchanged one |
| Draft-head files | `/ai/models/unsloth/Qwen3.8-Flash-Next-GGUF/MTP/` | Not used: no gain in this engine (below) |
| Daily start script | `/ai/models/qwen-tokenwing` (`server/qwen-tokenwing.sh`) | **Fails now**: it still names the deleted 4-bit file. To be pointed at the new 4-bit file |
| Launch-cost test programs | `/ai/tokenwing-tests/` (`bench/rocm-launch/` in the project) | Stand-alone, AMD card |

**Speeds of the uncensored IQ4_XS file** (both cards, the 1660 holds the experts of layers 4 to 7)

| Context | Test | Write, tok/s | Setting |
|---|---|---|---|
| 8K | short repeated prompt | 28.7 to 29.0 | as before |
| 8K | short repeated prompt | **30.2** | no prediction (`MOE_STREAM_GUESS_CHEAP=2`), 14 threads |
| 196K | short repeated prompt | 28.2 | as before |
| 196K | chat tasks (fresh prompts) | 27.0 | as before |
| 196K | chat tasks (fresh prompts) | **27.5** | cache warm-up (`MOE_STREAM_WARM=1`) |

**How a test server is started** (from the Mac, in the project folder; `SERVER` = the server's address; it listens on
port 9941 of the server only):

```bash
ssh root@SERVER 'BIN=/ai/tokenwing/build-dl-noomp/bin/llama-server MODEL=/ai/models/Qwen3.8-Flash-Next-Uncensored-IQ4_XS-tokenwing/Qwen3.8-Flash-Next-Uncensored-AD-3.86bpw-IQ4_XS.tokenwing-00001-of-00002.gguf THREADS=12 MOE_STREAM_GUESS_HC_FUSED=1 MOE_STREAM_WARM=1 bash -s -- 196608 --device ROCm0,CUDA0 -ts 1,0 --moe-stream-gpu-layers-device CUDA0=4,5,6,7 --moe-stream-hip-mmvq 1 --moe-stream-hc-silu 1 --moe-stream-hc-q8 1 --moe-stream-hip-sync 1 --moe-stream-lookahead 1 --moe-stream-timing 1' < bench/start-tokenwing.sh
```

```bash
ssh root@SERVER 'bash -s -- stop' < bench/start-tokenwing.sh
```

For small context put `MOE_STREAM_GUESS_CHEAP=2` in place of `MOE_STREAM_WARM=1`, `THREADS=14`, `RAMFREE=1536MiB`
and `8192` in place of `196608`.

**What we learned on 29 Nov** (details in `bench/results.md`)

1. The server's stop at 23:30 on 28 Nov was a `shutdown now` typed in a terminal, not a memory problem.
2. On the 4-bit file the processor's expert step waits for system memory: 365 µs per layer as it is, 159 µs when the
   weights are already in the processor's cache. Our patch 4 reads the predicted experts into the cache while the
   card works (`MOE_STREAM_WARM=1`, build without OpenMP). It was written for the 4-bit file and has **not been
   measured there** (the file was gone). On files with small experts it helps little, because there the card sets
   the pace.
3. The card runs about 2,740 small programs per token, and each costs at least 2.4 µs to start on ROCm whatever it
   does. No setting lowers that. More queues or the "any order" flag do not fit this engine's step order.
4. When every expert fits in system memory (IQ4_XS file with four layers on the 1660), the prediction of the next
   layer's experts is wasted work for the card: 3 ms per token. Our patch 5 removes it (`MOE_STREAM_GUESS_CHEAP`).
   It gains 1 ms per token at small context and loses at 196K, where the processor is the slower side.
5. A call with several tokens costs about 36 ms per token whatever the count. So a draft head (guessed tokens that
   are checked in one call) gives nothing in TokenWing as it is.

**When the uncensored 4-bit file has arrived** (the plan, most useful first)

1. Prepare it for TokenWing like the old 4-bit file: merge the parts, split so that the lookup table is alone in
   file 2, repack file 1. `/ai/models/prep-uncensored-tokenwing.sh` is the script used for the IQ4_XS file; copy it
   and change the three names at its top (the split count stays 1223). About 10 minutes, needs about 230 GB free
   while it runs.
2. Optional, as on 28 Nov: use the 8-bit lookup table as file 2 (a second name for file 1 and a link to
   `…engram-Q8_0.part2of2.gguf`). Only right if the edit left the lookup table unchanged (the notes in §6.1 say so).
3. Start it as above with `--moe-stream-gpu-layers-device CUDA0=5,6,7` (three layers fit with 3 MB experts) and
   **`MOE_STREAM_WARM=1`**. Measure with and without it: 8K short test, 196K short test, chat tasks.
   Before: 26.0 / 22.9 to 23.1 / 17 to 20 tok/s.
4. Put the best setting into `server/qwen-tokenwing.sh` (model path, `build-dl-noomp`, the switch), install it as
   `/ai/models/qwen-tokenwing` and test from OpenCode (`llama/Qwen3.8-Flash-Next`).

**Open points**

- Patch 5 is not verified numerically. The engine's text is not the same from run to run even without changes, so
  compare next-token probabilities (`bench/probe_next_token.py`, run it on the server against port 9941, once per
  setting, giving the first result file as the second argument).
- 30 tok/s on a real 4-bit file is **not reached** (26.0 at best, on the short test). What could still add speed
  there, by our estimate: the warm-up (up to 10 ms of 38 per token if the prediction were always right; it is right
  for about 57 to 69% of the experts), then fewer launches on the card.
- The project's two Claude sessions share one project folder on the Mac. Commit only your own files.

### 6.0b DeepSeek V4.1 Flash on TokenWing (started 2026-11-29)

**State of 30 Nov: §6.0c** (co-processor, writing memory, today's speeds); the text below is the state of 29 Nov evening.

The owner asked on 2026-11-29 to make TokenWing run DeepSeek V4.1 Flash with a 196K context. **It runs.**

```bash
/ai/models/deepseek-tokenwing start
```

```bash
/ai/models/deepseek-tokenwing stop
```

```bash
/ai/models/deepseek-tokenwing status
```

It serves the uncensored Coder build on the daily port 9931 under the name `DeepSeek-V4.1-Flash-Coder` (same API key
as `run-server`; stop `run-server`, `inkling-196k` or `qwen-tokenwing` first). OpenCode on the Mac lists it as
`llama/DeepSeek-V4.1-Flash-Coder`. Checked through the port: a tool call comes back correctly, thinking is separated
from the answer.

| At 196K context (state 29 Nov 15:20) | Speed |
|---|---|
| Reading a 12,000-token prompt | 211 tok/s (one minute) |
| Reading 25,000 / 50,000 / 104,000 tokens | 200 / 185 / 158 tok/s |
| Writing after a fresh long prompt | 11 to 12 tok/s |
| Writing once the card's expert pool has adapted to the text | about 13 tok/s |

Goal set by the owner on 29 Nov 13:40: **150 tok/s reading and 20 tok/s writing at 196K with real, large
prompts.** Reading is reached (it was 53 in the morning and 120 at noon). Writing is not; what limits it and what
could still be built is at the end of this section.

**The full model (set up 29 Nov 16:10).** The same script serves the complete DeepSeek V4.1 Flash 1017
uncensored (AtomicChat "3.58bpw Q2_K": 384 experts per layer where the Coder build has 192, experts 182 GiB
against 61 GiB, its own 5-bit lookup table) under the name `DeepSeek-V4.1-Flash-Full`:

```bash
/ai/models/deepseek-tokenwing start full
```

`start` without a word is the Coder build; `stop` and `status` are the same for both, and only one of the two
runs at a time. The files are in `/ai/models/DeepSeek-V4.1-Flash-1017-Uncensored-Q2_K-tokenwing/`, made from the
download by `prep-deepseek41-q2k-tokenwing.sh` (22 minutes). OpenCode on the Mac lists it as
`llama/DeepSeek-V4.1-Flash-Full`.

| Full model at 196K context (29 Nov 16:30) | Speed |
|---|---|
| Reading a 2,000-token prompt | 50 tok/s |
| Reading a 12,400-token prompt | 102 tok/s |
| Writing | about 5 tok/s |

It is slower than the Coder build because only 27% of its experts fit in fast memory (82 per layer in system
memory, 560 on the AMD card, layer 2 whole on the 1660); the rest comes from the SSD. One written token takes
about 190 ms: cards 89 ms, processor 60 ms, waiting for the SSD 40 to 50 ms (19 experts per token that nothing
predicted, 2.7 ms each). A prompt of 2,000 tokens or more touches nearly every expert once, so it costs 40 to
60 s whatever its length. The SSD itself is fine (PCIe 4 x4, 4.5 GiB/s measured; the engine uses two thirds).
Details and the list of what would speed it up: `bench/results.md`, section 6 of 29 Nov.

**What was done** (numbers in `bench/results.md`, section of 29 Nov 09:50)

1. TokenWing v0.2.0 did not know the model type `deepseek41`. Its code is mainline llama.cpp of late October with
   the 4.1 parts missing, so we merged mainline's own two commits for the type into it (patch 0006 in
   `patches/tokenwing/`; `deepseek41-merge-from-mainline.sh` there repeats the merge). On the server this is the
   branch `deepseek41` of `/ai/tokenwing`; `build-dl-noomp` is built from it.
2. The file had to be repacked for TokenWing. The usual merge tool cannot do it (it holds the 105 GiB lookup table
   in memory), so `server/gguf_join_parts.py` joins the five model parts and the lookup table file is used as it
   is. `server/prep-deepseek41-tokenwing.sh` is the whole recipe; the result is in
   `/ai/models/DeepSeek-V4.1-Flash-1017-Uncensored-Coder-IQ2_XXS-tokenwing/` (72 GB + a block-sharing copy of the table).
3. Settings that matter: prompt pieces of 512 tokens (`-ub 512`; with 2,048 the card's work buffer takes 7 GiB at
   196K and the card pool is empty), a memory margin of 5 GiB (`--moe-stream-ram-free`; reading a long prompt needs
   about 2 GiB more than writing, and with 2 GiB the server ran into its own memory limit), the 1660 holds the
   experts of layers 0, 1, 2.
4. The port was checked against mainline: same best next token on 8 of 8 test prompts, and probabilities as close
   as mainline's own two card paths are to each other.

**Not done yet, most useful first**

- Reading speed, done 29 Nov 11:35: 53 to about 120 tok/s. Three things (table in `bench/results.md`): the card now
  takes prompt pieces of 32 tokens and more (the last, shorter piece used to go to the processor and took most of
  the time), the card's batched kernel learned the 1-bit format IQ1_M (our patch 7, checked with `test-backend-ops`
  on both cards), and experts are copied to the card ahead of use. It was not the SSD, as first guessed.
  Pieces larger than 512 tokens crash the engine's prompt path.
- Reading, afternoon of 29 Nov: 120 to 158-211 tok/s (table and details in `bench/results.md`, section of 11:40).
  Three changes, all ours, patches 8 to 10 in `patches/tokenwing/`:
  1. The layer-by-layer prompt mode (`--moe-stream-layer-major 1`) now works for this model type: each expert
     goes to the card once per prompt call, not once per 512 tokens. It gives the normal mode's numbers exactly
     in the strict test. The engine's `--moe-stream-window` feature must stay **off** on this machine (its page
     moves fail and the server grows until its memory limit stops it).
  2. The GTX 1660 was running kernels written for tensor cores, which it does not have (a slow fallback: its
     three layers took 40% of all reading time). The NVIDIA module is now built with
     `-DCMAKE_CUDA_FLAGS=-DGGML_CUDA_NO_TURING_MMA -DGGML_CUDA_FORCE_MMQ=ON`: 6 times faster there. This
     affected every TokenWing run with layers on the 1660, Qwen included: rebuild before measuring Qwen again.
  3. The prompt's attention step compared every token with every compressed row on the AMD card (the sparse
     form existed only for cards with matrix instructions). Our sparse mode for the "tile" kernel removes that:
     reading no longer falls off with context length (155 to 200 tok/s at 25,000 tokens).
- Writing, afternoon of 29 Nov: 9.9 to 11-12 tok/s after a long prompt. The context cache is now 16-bit
  (`-ctk f16 -ctv f16`; with 8-bit the card unpacked and rotated it for every token), the card pool's ranking
  ages over the prompt's tokens (patch 11) and the pool adapts every 4 tokens.
- Done 29 Nov 11:00: the model now hands the engine a prediction of the next layer's experts (13.5 to 14.2 tok/s,
  disk waits halved). The cache warm-up (patch 4) does **not** help this model: its processor step is limited by
  the arithmetic of the 1-bit and 2-bit formats, not by memory.
- **Why writing is at 11 to 13 and not 20 tok/s.** A written token passes 40 layers one after the other; in each
  the AMD card works first (attention, router), then the processor computes the experts that are not on a card.
  Measured per token after a 12,000-token prompt: cards 52 ms, processor 34 ms. The processor reads about 1 GB
  of expert weights per token, close to what its memory delivers; half of the expert picks are served from the
  AMD card's pool (24 experts per layer fit). The card's part is mostly the 5-bit dense products (this card has
  no integer dot-product instruction) and about 65 small steps per layer.
  Not built yet, largest first: each layer's shared expert computed on the 1660 while the processor works (about
  8 ms per token); a faster 5-bit product for this card; the 1660's memory as a second pool of hot experts
  instead of three whole layers; fewer and merged small steps. My estimate with all of them: 16 to 18 tok/s.
- Writing, evening of 29 Nov (details in `bench/results.md`, section of 18:15): 18.2 tok/s on a first reply,
  18.9 on later ones (600-token rewrite). Settings do not move it (threads, clocks, warps, idle states, prompt
  piece size, non-waiting copies; a merge of the small card steps was built and gave nothing). Patch 13 moved one
  group of card steps into the card's idle time. The engine's timeline (`GGML_TRACE=file`) shows per layer: card
  0.5 ms up to the expert choice, then the processor's experts 0.57 to 0.7 ms while the card needs 0.26 ms for
  its share. The processor's expert step is the long pole. Next, in our own code: the 1660 as a second pool of
  hot experts for every layer, a zero-copy hand-over (card kernels can read the processor's page-locked memory
  directly, `bench/handoff_bench.cpp`), our own 5-bit dense kernel.
- Full-performance mode now pins every clock of the AMD card (fabric, SoC and memory clocks were floating).
- The 4-bit DeepSeek files (445 to 500 GB) were not tried.

### 6.0c Night of 29 to 30 Nov: the three uncensored models (where we stopped at 09:00)

The owner's goal, set 29 Nov 20:10: big changes in our own code for the uncensored Inkling 2 Mini, the uncensored
4-bit Qwen3.8-Flash-Next and the uncensored DeepSeek V4.1 Flash Coder until 09:00, with **no shortcut that makes a
model less intelligent or less precise**. All numbers: `bench/results.md`, the sections of 29 Nov 20:15 and later.
Engine changes: patches 15 to 19 in `patches/tokenwing/` (README there). The Mac lost its connection to the server
from about 00:30 to 06:00; nothing ran in that time.

**Start one of them** (same daily port 9931, same API key; stop one before starting another):

```bash
/ai/models/inkling-196k start uncensored
```

```bash
/ai/models/qwen-tokenwing start
```

```bash
/ai/models/deepseek-tokenwing start
```

Each has `stop` and `status` in place of `start`. In OpenCode on the Mac: `llama/Inkling-2-Mini-Uncensored`,
`llama/Qwen3.8-Flash-Next`, `llama/DeepSeek-V4.1-Flash-Coder`.

**State on the morning of 30 Nov, 196K context**

| Model | Reads | Writes |
|---|---|---|
| Inkling 2 Mini uncensored (fast llama.cpp build) | 806 to 820 tok/s short, 706 to 722 at 47,700 tokens, 507 at 103,000 | 65 tok/s short, 58.7 at 47,700, 50 to 52 at 103,000. Not changed this night; on the daily port since 07:20 |
| Qwen3.8-Flash-Next uncensored 4-bit (TokenWing) | 155 to 167 (2,400 tokens), 375 to 400 (15,400), 505 (50,600) | 22.6 on chat tasks; a 300-token reply of code after a fresh 15,500-token prompt 22.2 once two replies were written (it was 18.5); 19.3 to 19.5 after a fresh 50,700-token prompt (it was 14.6) |
| DeepSeek V4.1 Flash Coder uncensored (TokenWing) | 160 to 180 (2,000 tokens), 230 (12,400), 195 (40,500) | 19.0 to 19.6 on a repeated 600-token rewrite; a 300-token reply of new code after a fresh 12,400-token prompt 15.2 to 16.2 once two replies were written (it was 12.5); code follow-ups in a session 16 to 17.5 |

The same two tests on all three (30 Nov 07:57; `bench/ramp.py` and `bench/session_test.py`): a 300-token reply after
a fresh prompt of 12,400 to 15,500 tokens runs at 62.9 tok/s on Inkling (flat from the first token), 22.2 on Qwen
(21 over its first 100 tokens) and 16.0 on DeepSeek (13.6 over its first 100); in a session with the prompt cache
code follow-ups run at 61 to 62, 17.5 to 22.3 and 16.2 to 17.5 tok/s.

**What was built this night** (all in our own code; none changes a result except patch 17, which is more exact)

1. **Qwen: one-token attention reads only the positions the model selected (patch 17).** Qwen picks 2,048
   positions per attention layer and token, but with its 8-bit context cache the engine scanned the whole cache
   with a mask: 1 ms per attention layer and token at 50,000 tokens. The kernel got a mode that works on the list
   of selected rows, and the list is made in parallel. The call went from 79 / 227 / 436 us (4K / 16K / 32K rows)
   to 41 / 48 / 50 us. Its sums are 32-bit instead of 16-bit: the error against the processor's reference result
   fell from about 1e-6 to about 5e-9 (a first version with 16-bit sums was slightly less exact than the old
   kernel and was not kept). All 4,064 attention tests pass on both cards. Writing at 50,600 tokens: 14.6 to
   16.6 to 17.1 tok/s; the gain grows with the context.
2. **Qwen survives long prompts.** The engine's "window" feature ended a 15,000-token prompt in a memory fault on
   the AMD card (it moves memory pages that the card is still copying from). It is off in the start script now
   (`--moe-stream-window 0`), as for DeepSeek.
3. **DeepSeek: the GTX 1660 as a co-processor (patch 16).** Instead of all experts of three layers it holds 14
   often-used experts of every layer and computes them while the processor computes the others: 18.2 to 18.9 to
   19.0 to 19.6 tok/s on the rewrite test, same text. On by default in the start script (`COPROC=0` = old
   layout). It gives nothing on Qwen (the AMD card is the slow side there) and is not used there.
4. **"Writing memory" for both TokenWing models (patch 19).** After every prompt a reply started at about half
   speed and needed 400 to 500 tokens to recover, because reading the prompt empties most of the AMD card's
   expert pool and wiped the engine's record of which experts writing uses. Now the record survives a prompt, the
   pool is refilled from it (also straight from the model file) while the card is idle, and the reply starts when
   the pool is full (a wait of 0.8 to 2 s, only after a prompt part large enough to empty 256 pool places or
   more; a short follow-up turn does not wait). DeepSeek, 300-token replies after fresh 12,400-token prompts:
   12.5 tok/s before; with it the first reply after a start is unchanged, the second 13.7 to 14.3, **from the
   third on 15.2 to 16.2 (+24 to +30%)**, with 63% instead of 47% of the expert picks on the cards. The first 100
   tokens are still the slowest part (13.6 instead of 10). Qwen, 300-token replies of code after fresh
   15,500-token prompts: 18.5 before, 22.2 from the third reply on (+20%); one case was slower, a prose reply
   right after code (19.7 against 21.1 tok/s). It is **on in both start scripts**; `WRITE_MEMORY=0` in front of
   a start command turns it off. Most of the gain is the pool part; the read-back into system memory adds 5 to 8% on
   Qwen and little on DeepSeek. Since 08:23 the engine also keeps this memory in a small file next to the model
   (`<model>.gguf.usage.json.wm`) and reads it at start, so the first reply after a start gains too: DeepSeek 12.1
   to 15.4 tok/s, Qwen 17.7 to 21.5 (delete the file or set `MOE_STREAM_WM_FILE=0` to start from nothing).
5. **Measuring tools**: time marks inside a card piece (`GGML_TRACE_NODES`, patch 15), the test program prints its
   measured error and has Qwen's matrix shapes (patch 18), `bench/ramp.py` (writing speed per 100 tokens after a
   fresh prompt), `bench/ssdlat.py` (the SSD's latency for expert-sized reads), `bench/rocm-launch/launchbench4.cpp`.

**What we learned** (so nobody measures it again)

- A Qwen layer is about 100 small card steps (57 launches after the engine's own merges) and 122 MiB of weights;
  at 2.4 us per launch and the card's memory speed that is 365 us, and the engine needs 530 to 580 us. The dense
  kernels alone run at memory speed. So what is left on the card is the number of steps, spread evenly over the
  layer: only a rewrite of the whole one-token layer as about 20 own kernels would give the 30 tok/s (estimate:
  9 ms of 44 per token). Not started; an earlier merge of 400 launches gave nothing because its kernels were
  slower than the steps they replaced.
- A copy inside a recorded launch list costs the same as a kernel (2.4 us). Time marks cost 12 to 18 us each and
  are not exact for single small steps.
- The SSD (WD Blue SN5000) needs 0.5 ms for one 0.9 MiB piece and 0.9 ms for a whole Qwen expert, and no more
  than 4.5 GiB/s in all: a missing expert costs about 1 ms (Qwen) or 2.7 ms (DeepSeek) whatever the software
  does. Qwen waits 9 to 13 ms per token for the SSD after a fresh prompt.
- This engine gives log-probabilities that differ by up to 1.0 for the same request twice (also before our
  changes). A precision check of a kernel has to be made at kernel level against the processor reference
  (`TEST_PRINT_ERR=1`), not on the whole model.
- DeepSeek's writing does not fall with the context (15.7 tok/s after 12,400 tokens, 15.6 after 40,500).
- Inkling's writing falls with the context because of the model itself, not a kernel: 8 full-attention passes per
  token read the whole cache (830 MB per token at 47,700 tokens), and they run at 87% of the card's memory speed.
- In a session with the prompt cache DeepSeek writes code follow-ups at 16 to 17.5 tok/s; a switch to prose drops
  to 11, because other experts are needed than the cards and the memory hold.
- Keeping the pool out of a prompt's reach (`--moe-stream-vram-lend-prompt 0`) is worse.

**Open, most useful first**

1. The slow first 100 tokens of a reply (both TokenWing models): keep the experts of the borrowed pool places
   through a prompt instead of reading them back, and rank the pool for the start of a reply.
2. Qwen at 30 tok/s: the one-token layer as about 20 own kernels (see above).
3. Qwen at 100,000 tokens and more: the scoring of the position groups and the choice of the best 512 still grow
   with the context (128 and 77 us per attention layer at 50,600 tokens against 67 and 35 us).
4. Inkling: nothing new this night. Its writing is close to the card's memory speed (also at long context, see
   above); ideas are in §6.10.

### 6.0d Inkling 2 Mini, 30 Nov morning: sampling and step order (where we stopped at 11:10)

The owner's goal, set 30 Nov 08:50: Inkling 2 Mini at **1,000 tok/s reading and 70 tok/s writing** at real context
sizes, no loss of accuracy or capability, faster on real OpenCode tasks, big changes in our own code first. The
owner stopped the work at 11:00. **Not reached: writing 64.5 tok/s, reading 820 tok/s** (9,000 tokens loaded, 196K
context). Numbers: `bench/results.md`, the two sections of 30 Nov 09:00 and 10:20.

**What changed** (engine tree `/ai/llama.cpp-fusion`, branch `test-loads5`, HEAD `f593db489`; the daily build
`build-cuda-vulkan-nomma` has both; the daily start script is unchanged):

| Patch | What | Effect |
|---|---|---|
| 10 | The pick of a token from all probabilities (Inkling's own sampling defaults, what OpenCode gets): exp() with vectors that return the bits of the C library's expf, the sum still in token order, no 2.4 MB candidate list | default sampling 55.0 → 63.6 tok/s; same seeded output |
| 11 | The card steps of a token in order of their dependency levels: 1,486 → 1,061 barriers for the same 2,010 steps | 15.79 → 15.53 ms per token; same seeded output |

A real OpenCode task (`bench/opencode-task/oc_task.sh`) wrote at 59.0 tok/s in the morning and at 64.4 to 64.9
with both patches. Off switches: `LLAMA_SAMPLER_DIRECT=0`, `LLAMA_SAMPLER_DIST_FAST=0`, `GGML_VK_LEVEL_ORDER=0`.

**How to check them again**

```bash
cd /ai/llama.cpp-fusion && build-cuda-vulkan-nomma/bin/bench-sampler-vocab exp-all && build-cuda-vulkan-nomma/bin/bench-sampler-vocab
```

(every float against expf, then picks and probabilities against the plain loop: must end with "all picks and all
probabilities have the same bits"). In the server: `bench/ident_probe.py` prints one hash per seeded request; the
hashes of a fresh start must be the same with the switches off and on.

**What a written token is made of now** (15.5 ms): about 11 ms the 43 passes on the AMD card, 3.15 ms the 5 layers
on the GTX 1660, the rest output layer, pick and hand-over. For 70 tok/s it has to be 14.3 ms.

**Where to continue**, in the order I would take it (the gains are my estimates, not measurements):

1. **The slow state.** Some stretches of 20 to 40 s run at 16.0 to 16.3 ms per token instead of 15.5, with any
   step order, also with the server on the performance cores. Not explained. Start with `bench/inkling-token/
   mode_probe2.py` until it catches slow requests, and compare the AMD card's clock and the processor's sleep
   states with fast ones. Until this is found, measure with the server pinned (`taskset -a -cp 0-11 <pid>`) and
   several runs.
2. **Shorter dependency chain on the AMD card.** A barrier costs about 1.45 µs and the chain is 978 steps long, so
   only merged steps help further: the 195 copies per token (`CONT`) between the mixing step and its readers, and
   the weighted sum of the 8 expert results (one `MUL` and 8 `ADD`). About 0.1 ms per level removed in every pass.
3. **The GTX 1660's 5 layers** read their weights at 110 to 220 GB/s, a plain read reaches 205 to 300. Kernels of
   our own for its matrix-times-vector steps (q8_0, and the expert steps in q8_0, Q5_K and NVFP4): perhaps 0.3 to
   0.5 ms. To check first: llama.cpp's standard CUDA path rounds the input of such a step to 8 bits per group of
   32 values; a kernel that keeps the input in full precision would be more exact, not less (I did not verify
   this in the code of this tree).
4. **Reading** was not touched: the plan was a shader for the NVFP4 experts in prompt batches (the experts were
   40% of the reading time; the card converts NVFP4 to 16-bit floats first).

Ruled out this morning: a faster top-k (off with these defaults, and slower on real logits), another layer
placement (18 to 22 on the 1660 is the best for the memory there is: `layer_bytes.py`), moving one more layer to
the AMD card (0.49 GB free, a layer needs 0.58), CUDA graphs (0.1 ms), the 1660's clocks (at the top while it
works). Measuring tools and switches: `bench/inkling-token/README.md`.

### 6.0e One router for every model (2 Dec 2026)

> **State: NOT installed.** On 2 Dec afternoon, at the owner's request, the server was put back exactly as it was that
> morning: the service, `/ai/engines`, `/usr/local/bin/ai`, `/ai/llama.cpp-router` and its branch `router-engines` were
> removed, and `run-server`, `models.ini` and `/ai/GUIDE.md` are this morning's files again (checked against `main`). The
> old router runs again (plain build, old menu, Qwen-35b loaded), started detached with `setsid` so that it outlives
> an SSH session (log `/tmp/run-server.log`; stop with `pkill -x llama-server`). The owner installs the new setup from
> this branch. What it needs on the server, in this order: the router, built from `sources/llama.cpp` of this branch
> (it already contains patch 12; same build options as `build-cuda-vulkan-nomma`), `server/engines/*` into
> `/ai/engines/`, `server/ai` into `/usr/local/bin/`, `server/models.ini`, `server/models-legacy.ini` and
> `server/run-server` into `/ai/models/`, `server/ai-router.service` into `/etc/systemd/system/` (then `restorecon`,
> `systemctl daemon-reload`, `systemctl enable --now ai-router`). The router program path in `run-server` must match
> where the router is built (`/ai/llama.cpp-router/build-cuda-vulkan-nomma/bin/llama-server` in the first install).
> Since 2 Dec the engine sources are in this repository (`sources/`, see 6.3a): `sources/llama.cpp` one commit before
> patch 12 is exactly the Inkling engine that runs, and `sources/tokenwing` is exactly the TokenWing that runs.
> `scripts/build-engines.sh` builds both, as any user, with the options of the running builds (read from their
> `CMakeCache.txt`; `--dry-run` shows the commands); the results are `sources/llama.cpp/build/bin/llama-server` and
> `sources/tokenwing/build/bin/llama-server`. The starters in `server/engines/` still name the old build paths under
> `/ai`; point them at these when installing.
> Not restorable: the launcher logs and TokenWing's learned usage files (`*.usage.json`, `*.wm` next to Qwen3.8 and
> both DeepSeek models) were updated by the test runs of that day, as by any use.

**The owner's request:** the fastest version of each model as the default, switching models inside OpenCode without
any extra work, and easy to add models and custom set-ups. **Before:** the daily router ran the stock build (Inkling at
14 tok/s through it), was started by hand inside an SSH session, and every fast version needed its launcher script,
typed over SSH after stopping whatever ran. On 2 Dec the router stopped at 11:26:49, when the SSH session that had
started it the evening before closed. (The server had restarted on 1 Dec at about 20:10 and got a new network
address; the address is kept out of this guide.)

**What was built** (project repository branch `router-engine-switching`):
1. **Router patch 12** (`patches/0012-server-router-engine-per-model.patch`): three preset-only options, `engine`
   (the program that starts a model), `engine-env` (extra environment) and `engine-args` (extra arguments appended
   unchecked). Like `stop-timeout` they are never passed on as arguments. Tree `/ai/llama.cpp-router` (worktree,
   branch `router-engines` on `test-loads5`, commit `6840cf74c`), built by `build_router.sh` in 1 min 46 s.
2. **Starters** in `/ai/engines`: `llama-fast`, `llama-plain`, `tokenwing` and `common.sh`. Each one checks
   full-performance mode, waits up to 30 s until the cards are free (AMD under 1,024 MiB, NVIDIA under 512 MiB;
   idle is 16 and 1 to 4 MiB) and refuses to start otherwise, then `exec`s the engine. TokenWing's settings are in
   flag sets (`flags/qwen38.txt`, `flags/deepseek41.txt`), copied from the launchers and compared token by token;
   they come first on the command line, so an entry's own settings and engine-args win (custom set-ups).
3. **The menu** `/ai/models/models.ini`: the 8 models of OpenCode's list with short names (`inkling`, `inkling-unc`,
   `qwen38`, `deepseek`, `deepseek-full`, `qwen35`, `qwen35-unc`, `ornith`). The `-long` entries and the slow
   Inkling entry are gone; the old menu is `models-legacy.ini`.
4. **The service** `ai-router` (enabled): started through bash (SELinux enforcing, files in `/ai` are `default_t`),
   `Restart=always`, `KillMode=mixed`, `TimeoutStopSec=90`, `MemoryMax=44954M`, `MemorySwapMax=0` (the TokenWing
   launchers' limit, all memory minus 3 GiB, now for the router and its model together; TokenWing processes still
   set `oom_score_adj` 900).
5. **`ai`** (`/usr/local/bin/ai`), see §4.3. The key reaches curl through a file descriptor, never a command line.
6. **On the Mac:** `scripts/sync-opencode-models.py` fills OpenCode's model list for provider `llama` from the menu
   and adds `timeout` / `headerTimeout` (30 min) and `chunkTimeout` (10 min), the values of the Bonsai provider.
   `bench/probe_tokens.py` got `--key-file` and `--model` (for the router).

**Checks, all on 2 Dec:**
- TokenWing's server speaks the router's child protocol: the same command strings, and its states are a subset of
  the router's (the router stops on purpose at an unknown state).
- Each model started through the router against the same model started by its launcher: the same program, the same
  settings and the same environment (normalised `/proc/<pid>/cmdline` and `environ`), for Inkling, Qwen3.8,
  DeepSeek Coder and DeepSeek Full. Qwen 3.6 (both) and Ornith: the same as under the old router.
- Speed, `bench/bench.py` (2,330-token prompt, 256 tokens written, temperature 0), launcher against router:

| Model | Launcher read / write | Router read / write | Note |
|---|---|---|---|
| Inkling 2 Mini | 823.6 / 66.2 | 827.4 / 66.2 | same output, `f64a2a77aa` |
| Qwen3.8-Flash-Next | 155.4 / 17.9 | 157.9 / 19.9 | TokenWing varies 16.8 to 21 between runs |
| DeepSeek Coder | 160.4 / 17.6 | 163.6 / 19.7 | 2 runs each |
| DeepSeek Full | | 16 / 5.0 | short prompt; answers |

- Loading through the router, including stopping the previous model: Inkling 6 s, Qwen 3.6 12 to 14 s,
  Qwen3.8 25 s, DeepSeek 24 to 26 s.
- Robustness: the router killed hard (`kill -9`) with Inkling loaded: the model process gone after 1 s, the cards
  empty, the router back after 7 s. The service stopped while Qwen3.8 was loading: 1 s, nothing left on the cards.
- OpenCode end to end (`opencode run -m llama/<name>`): Inkling answered in 21 s, then DeepSeek in 88 s (the switch
  plus reading OpenCode's ~10,000-token instructions).

**Qwen 3.6 and Ornith moved to the patched build on the owner's decision (2 Dec).** Measured first, with the same
settings on `llama-plain` and on `llama-fast`, they read much faster and write a little faster on the patched build: Qwen 3.6 597 → 850 / 41.7 → 43.1,
uncensored 718 → 1,079 / 46.9 → 47.9, Ornith 639 → 942 / 43.2 → 44.3. Greedy text: Qwen 3.6 the same on prompt
sizes 40 and 120, parts at token 142 of prompt size 10 on a near-tie (0.53 / 0.47); uncensored the same; Ornith
differs. Against a full-precision run (stock build with `GGML_VK_DISABLE_F16=1`), top-candidate probability
differences (`compare_probes.py`, 256 tokens):

| Prompt size | Stock against reference | Patched against reference |
|---|---|---|
| 10 | same text to token 142; median 0.00015, 95% 0.016, max 0.045 | same text all 256; median 0.00013, 95% 0.021, max 0.041 |
| 40 | all 256; median 0.00008, 95% 0.018, max 0.056 | all 256; median 0.00010, 95% 0.014, max **0.102** |
| 120 | all 256; median 0.00006, 95% 0.014, max 0.065 | all 256; median 0.00007, 95% 0.018, max **0.123** |

Typical differences are the same, but the largest single shift is about twice as large on two of three prompts, so
it was not shown to be as accurate. The owner was shown these numbers and chose the patched build ("Move them").
Through the service afterwards: Qwen-35b 854 / 43.3, uncensored 1,096 / 47.9, Ornith 937 / 44.4 tok/s, each with
the same output as in the test above. The way back is one line per entry (`engine = /ai/engines/llama-plain`) and
`ai reload`; the menu before the move is `/ai/models/models.ini.bak-2026-12-02-qwen-plain`.

**Not done:** a real restart of the server (the address changed at the last one: reserve it in the home router
first). The router has its own tree: when `/ai/llama.cpp-fusion` moves on, put patch 12 on the new branch and
rebuild the router.

**The way back**, if ever needed: `systemctl disable --now ai-router`, then
`cp /ai/models/run-server.bak-2026-12-02 /ai/models/run-server` and
`cp /ai/models/models.ini.bak-2026-12-02 /ai/models/models.ini`, and start `run-server` by hand as before.

### 6.1 Status at a glance (2026-11-28)

| Item | State |
|---|---|
| Main server (`run-server`, port 9931, `models.ini`) | Still the original build and presets (Inkling there still writes at ~14 tok/s). One change on 2026-11-28: stable device names, see the note at the top. Backups: `*.bak-2026-11-28-device-names`. |
| Inkling 2 Mini on a test build, both cards | **Works.** 196K context: read 590, write 65 (was 65 / 14); with 100K tokens loaded 336 / 52.6. Best build: `/ai/llama.cpp-fusion`, branch `test-loads4` (four upstream pieces + our six patches), started with `LLAMA_LAYER_DEVICES=18-22:CUDA0` and `-ts 0,49` (§6.0). The build before patches 3–6 is kept as `bin/llama-server.ref`. |
| Goal of 2026-11-28: 196K context and 60 tok/s | **Reached: 65 tok/s at 196K** on the standard test (§6.5a). |
| Project state | **Parked 2026-11-28.** Hand-over in §6.0. |
| Full-performance mode | **On at every start** since 2026-11-28 (`ai-perf-mode.service` runs `/ai/models/perf-mode on`). Stops the AMD card's clock flipping (48 vs 62 tok/s). See §6.4a. |
| Inkling native-format file | Downloaded: `/ai/models/Inkling-2-Mini-NVFP4.gguf` (17.63 GB, checksum verified 2026-11-28). Not tested yet; kept to compare quality later. |
| Goal | Custom software for this machine for maximum speed. Realistic target on the RX 6950 XT: ~90–115 write, ~1,800–2,200 read (analysis, not yet reached). |
| Baseline rule | Inkling 2 Mini is the minimum coding quality. Weaker models and 3-bit Inkling files are out. |
| Qwen3.8-Flash-Next | Downloaded to `/ai/models/Qwen3.8-Flash-Next-UD-IQ3_XXS/` (83.6 GB, 4 parts, all SHA-256 checksums verified 2026-11-28). Not loaded yet. Research done 2026-11-28, see `docs/qwen3.8-flash-next-research.md`: coding quality of the 3-bit file is uncertain, expect 12–24 tok/s writing with stock llama.cpp, always start it with `--load-mode mmap -lzm on`. **The 4-bit folder `/ai/models/Qwen3.8-Flash-Next-UD-Q4_K_XL/` (111 GB, used by `qwen-tokenwing`) was deleted on 2026-11-29 between 00:25 and 03:06**; no command record survives (no audit rules, the shells that were open then have not saved their history). Neither Claude session on the Mac (192.168.2.91) deleted it. The only other activity on the server in that window came from 192.168.2.219: two open root shells (pip and pipx installed 00:26–00:27), 39 quick logins 00:44–01:13 that look like an automated tool, and the draft-head download into `/ai/models/unsloth/` at 00:59. `qwen-tokenwing start` fails until the file is back or the script points to another file. **Uncensored 4-bit downloaded 2026-11-29 17:22, all checksums OK** (owner's choice): mrfakename's edit of Unsloth's UD-Q4_K_XL (experts and lookup table unchanged, 96 small tensors edited), parts 1 to 3 (82.5 GB) in `/ai/models/Qwen3.8-Flash-Next-Abliterated-UD-Q4_K_XL/`; part 4 is a hard link to the 3-bit file's identical lookup table (checked before linking). Not tested yet. Needs the TokenWing preparation (merge, split off the table, repack) before `qwen-tokenwing` can use it. |
| DeepSeek V4.1 Flash 1017 | Normal version skipped (smallest file 233 GB, expected 2–4 tok/s). **Uncensored Coder build downloaded 2026-11-29 08:08, checksums OK** (`Abiray/DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-Coder-GGUF`, 72.1 GB + 110.6 GB lookup table, half the experts kept for code) in `/ai/models/DeepSeek-V4.1-Flash-1017-Uncensored-Coder-IQ2_XXS/` (lookup table linked as part 6). Not tested yet. 4-bit uncensored options (445–501 GB) and two near options (AtomicChat Q2_K 335 GB, runs on mainline, **downloaded 29 Nov 15:32, all 8 checksums OK**, into `/ai/models/DeepSeek-V4.1-Flash-1017-Uncensored-Q2_K/` (8 parts), log `queue-deepseek-q2k.log`; not tested yet; pqhaz Heretic Q6_K 457 GB, needs a fork): `docs/uncensored-models.md`. TokenWing v0.2.0 cannot load `deepseek41` files. |
| Uncensored versions | Researched 2026-11-28: `docs/uncensored-models.md` in the project. Downloaded by `queue-uncensored.sh` (removed after all downloads finished; copy in `server/`, log `/ai/models/queue-uncensored.log` kept). **Both downloaded, checksums OK** (Inkling 28 Nov 22:26, Flash-Next 29 Nov 04:06). Not tested yet. Best fits: Inkling `JoaoZaokk/Inkling-2-Mini-Heretic-GGUF` UD-Q4_K_M (16.6 GB), Qwen3.8-Flash-Next `AtomicChat/Qwen3.8-Flash-Next-Uncensored-GGUF` IQ4_XS (85.3 GB), Qwen3.8-27B `0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF` Q4_K_M (16.5 GB). DeepSeek uncensored: 233 GB and up, skipped. |

### 6.2 Why Inkling 2 Mini was slow

- The file `Inkling-2-Mini-UD-Q4_K_M.gguf` (16.6 GB) stores the expert weights of layers 0–19 in **NVFP4** with per-expert
  `.scale` tensors: 40 tensors, 10,935 MiB, 69% of the file. That is the model's native format, so it is lossless for
  that part. Layers 20–23 experts are Q5_K / Q8_0; attention, embeddings and output are Q8_0.
- llama.cpp commit `a38695013` (PR #28898, merged 2026-11-27, eight commits before our build `8e23278c7`) made the
  **Vulkan backend reject every matmul whose weight has a quant scale** (`ggml-vulkan.cpp`:
  `if (ggml_get_src_scale(op, 0)) return false;`). So on the AMD card all NVFP4 experts fell back to the CPU and were
  computed from DDR4 RAM (~1.5 GB of weights read per token). Result: read 65, write 14.
- It was **not** a hardware limit. A build from before that commit is not an option either: that older code has no
  support for the `.scale` tensors in this file.
- Fix: PR #29791 ("vulkan: add fp8 and scaled matmul support", still open upstream on 2026-11-28).

### 6.3 Test copies of llama.cpp on this server

All are separate from `/ai/llama.cpp`, which is untouched. They are git worktrees of the same repository.

Since the evening of 2026-11-28 `/ai/llama.cpp-fusion` is on branch **`test-loads4`** (commit `40b12a5e3`): the
contents listed below for `test-fusion`, plus our patches 3–6 (`vec4` depth mix, `vec4` RMS norm, expert step
rows, `LLAMA_LAYER_DEVICES`). Branch `test-fusion` still exists at the state before them.

| Path | Contents | Builds |
|---|---|---|
| `/ai/llama.cpp-vkfix` (branch `test-vkfix`) | `8e23278c7` + PR #29791 | `build-cuda-vulkan/` static CUDA+Vulkan (`llama-server`, `test-backend-ops`); `build-dl/` dynamic backends: CUDA + **HIP** + Vulkan in one process |
| `/ai/llama.cpp-fusion` (branch `test-fusion`) | the above + upstream #33186 (tau expand) + commits `935b36b99` and `750346131` from closed draft PR #33116 (Vulkan fusions for Inkling) + **our own two patches** + open PR #32957 (expert selection with bias). All committed on the branch; the same series is kept as patch files in the project repository | `build-cuda-vulkan/` static CUDA+Vulkan |

Build notes:

- Static builds use the same options as `build-all.sh` (§3.3).
- The dynamic build needs: `-DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=ON`
  plus `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DGGML_HIP=ON -DROCM_PATH=/usr -DCMAKE_HIP_ARCHITECTURES=gfx1030 -DGGML_VULKAN=ON`.
  `GGML_NATIVE` must be off with `GGML_BACKEND_DL`. This **does** give CUDA and HIP in one program (devices `CUDA0`,
  `ROCm0`, `Vulkan0`), which corrects §3.2: the symbol clash only applies to static builds.
- Applying PR #33116 onto our tree gave two conflicts, resolved by hand: keep the new push-constant structs in
  `ggml-vulkan-push-constants.h`; keep the existing `max_nmse_err()` override in `tests/test-backend-ops.cpp`.
- Self-checks passed on `Vulkan0`: `test-backend-ops test -b Vulkan0 -o MUL_MAT_ID` (1292 OK, 0 failed) and the
  fusion tests DEPTH_MIX, LOOP_CTRL, SHORT_CONV, L2_CLIP, SITU (116 OK, 0 failed).
- The temporary test server listens on `127.0.0.1:9941` only and is stopped after each test.

### 6.3a Project repository (git)

Since 2026-11-28 the project folder on the Mac is a git repository (branch `main`), uploaded to GitHub as the
private repository `brolle96/inkling-2-mini-server`. It holds:

- `GUIDE.md` — a mirror of this file. This file on the server stays the one that is edited;
  `scripts/pull-from-server.sh` copies it (and `models.ini`, `run-server`, `build-all.sh`) into the repository.
- `bench/` — the test scripts and `results.md`.
- `patches/` — the llama.cpp changes as patch files on top of one upstream commit (`patches/BASE`), in the order
  given in `patches/README.md`: three upstream pieces (PR #29791, PR #33186, PR #33116) and our own patch.
- `scripts/make-llama-tree.sh /ai/new-folder` — recreates the patched tree on this server from those patches.
  Verified 2026-11-28: the rebuilt tree is identical to `/ai/llama.cpp-fusion` (same git tree hash).
- `sources/` (since 2026-12-02) — the source code of both engines with the patches applied, so a clone is enough to
  build them: `sources/llama.cpp` (upstream `8e23278c7`, then one commit per patch file; identical to
  `/ai/llama.cpp-fusion`, tree `02205c4a…`) and `sources/tokenwing` (TokenWing `2397632` from
  github.com/runmyai/tokenwing plus `patches/tokenwing`; identical to `/ai/tokenwing`, tree `a8c4f295…`). Both are
  MIT-licensed (`LICENSE` in each folder).

The API key file, model files and the server's address are deliberately not in the repository.

Working routine: edit this guide on the server, run `scripts/pull-from-server.sh` on the Mac, commit and push.
Experiments that may not work out go on their own git branch.

### 6.4 Running Inkling on both cards

Inkling has 24 real layers, but layers 6–17 run three times per token. llama.cpp splits it over 49 "slots" in the order
of `--device`; slots 24–47 are the repeat passes and share the weights of layers 6–17. Therefore:

- The **NVIDIA card must be listed first** and can only hold the non-looped layers 0–5. The AMD card keeps the loop.
- `--device CUDA0,Vulkan0 -ts N,(49-N)` puts the first N layers on the NVIDIA card. Example: `-ts 6,43`.
- Do not move tail layers with `-ot`: it moves weights but leaves their caches behind (much slower).
- The 6.6 GB `cudaMalloc` failure seen earlier is upstream issue #32910 (copies of looped experts); it does not occur
  once the experts live on the cards.

Example (fixed build, 4 layers on NVIDIA, 131K context):

```bash
/ai/llama.cpp-fusion/build-cuda-vulkan/bin/llama-server -m /ai/models/Inkling-2-Mini-UD-Q4_K_M.gguf \
  --device CUDA0,Vulkan0 -ts 4,45 -ngl all --split-mode layer -c 131072 \
  -ctk q8_0 -ctv q8_0 -fa on --load-mode none -t 6 -tb 20 -b 512 -ub 512 --jinja --parallel 1
```

### 6.4a Full-performance mode (`/ai/models/perf-mode`), added 2026-11-28

Power saving was costing speed, at random. The owner's rule for this box: power and heat do not matter, only
performance. One command switches all power saving off until the next restart:

```bash
/ai/models/perf-mode on
```

```bash
/ai/models/perf-mode status
```

```bash
/ai/models/perf-mode off
```

What it sets, and what each part is worth (measured, `bench/results.md`):

| Part | Setting | Effect |
|---|---|---|
| AMD card clock | `power_dpm_force_performance_level = manual`, top step written to `pp_dpm_sclk` | **The big one.** On `auto` the card runs the same work at either ~1,380 MHz or ~2,200 MHz, at random, and Inkling writes at 48 or at 62 tok/s. With this it is always the fast one (14 of 14 runs at 61.4–62.0). The level `high` does **not** hold the clock. |
| AMD card sleep | `power/control = on` | The card no longer switches off after 5 s without work, so no wake-up delay on the first request, and the clock setting is not lost. |
| NVIDIA clock | `nvidia-smi -pm 1`, `nvidia-smi -lgc 2100,2100` | About +2.5% write (60.8 → 62.3). The card then runs at ~1,900 MHz instead of dropping to 1,530. |
| Processor | governor `performance` | No measurable gain (62.0 vs 61.9); set anyway. |

**It is switched on at every start of the server** by the boot service `ai-perf-mode.service`
(`/etc/systemd/system/`, a copy is in the project folder under `server/`), enabled 2026-11-28 with the owner's OK.
Tested 2026-11-28 by starting it by hand: it works with SELinux enforcing. The real restart of 2026-11-28 23:46 switched it on by itself 15 s after boot; if the card drivers are not ready at boot it tries again every 5 s.

```bash
systemctl status ai-perf-mode
```

`systemctl stop ai-perf-mode` gives normal power saving until the next restart; `systemctl disable ai-perf-mode`
stops it coming on at boot. This applies to **every** model that uses the AMD card through Vulkan, not only Inkling.

Tools that found this: `bench/probe_runs.py` (state of both cards and the processor per test run) and
`bench/timeline.py` (the same, second by second, during one long generation).

### 6.5 Measured results (fixed prompt of 2,330 tokens, 256 tokens written, temperature 0)

Baseline, original build, AMD only, 262144 context: **read 65.5, write 14.1**.

Fixed build (`llama.cpp-vkfix`), Vulkan on AMD + CUDA on NVIDIA:

| Layers on NVIDIA | Read | Write | Largest context that fits (estimate from measured memory) |
|---|---|---|---|
| 6 | 534 | 42.4 | ~196K (262K only with `-ub 128`: read 364) |
| 4 | 597 | 46.7 | ~131K |
| 2 | 685 | 48.7 | ~65K |
| 1 | 722 | 49.3 | ~48K |
| 0 (AMD alone) | 798 | 50.0 | ~24K |

- Fewer layers on the slower NVIDIA card is faster but leaves less room for context. Context size itself does not
  change speed; **filled** context does: with a 103K-token prompt (6 layers on NVIDIA) read 297, write 29.4.
- Memory growth with context at `-ub 512`: ~17.5 MiB per 1K tokens on the AMD card, ~8.9 on the NVIDIA card.
- The text written was identical to the original build's at the 6-layer split. Other splits can word the answer
  slightly differently (different hardware does part of the maths); still correct.

ROCm instead of Vulkan on the AMD card (dynamic build, `--device CUDA0,ROCm0`):

| Layers on NVIDIA | Vulkan: read / write | ROCm: read / write |
|---|---|---|
| 6 | 534 / 42.4 | 631 / 40.8 |
| 4 | 597 / 46.7 | 727 / 41.4 |
| 2 | 685 / 48.7 | 864 / 42.5 |
| 0 (AMD alone, 8K) | 798 / 50.0 | 1071 / 43.6 |

ROCm reads 18–34% faster, Vulkan writes up to 15% faster, ROCm needs 0.4–0.8 GB more AMD memory. The upstream ROCm
crash with Inkling (issue #32732, reported on Windows) does not happen with Fedora's ROCm packages.

Fusion build (`llama.cpp-fusion`), Vulkan:

| Setup | Before: read / write | With fusion: read / write |
|---|---|---|
| AMD alone, 8K | 813 / 50.2 | 925 / 56.0 |
| 2 layers on NVIDIA, 32K | 685 / 48.7 | 769 / 54.3 |
| 4 layers on NVIDIA, 131K | 598 / 47.2 | 662 / 50.4 |
| 6 layers on NVIDIA, 196K | 530 / 41.3 | 581 / 42.7 |

Output identical before and after fusion (AMD alone).

Fusion build **plus our short-conv patch** (the best build so far):

| Setup | No fusion: read / write | PR #33116 fusion | + our patch |
|---|---|---|---|
| AMD alone, 8K | 813 / 50.2 | 925 / 56.0 | **943 / 62.1** |
| 2 layers on NVIDIA, 32K | 685 / 48.7 | 769 / 54.3 | **766 / 59.8** |
| 4 layers on NVIDIA, 131K | 598 / 47.2 | 662 / 50.4 | **659 / 57.0** |
| 6 layers on NVIDIA, 196K | 530 / 41.3 | 581 / 42.7 | **578 / 45.9** |

What the patch does: upstream #30139 (2026-11-27) reads the model's recurrent state in place, so the short convolution
reads its past values from the same memory it stores the new state to. The fusion from PR #33116 refused any overlap,
so the SHORT_CONV fusion never switched on in the real model (and its tests never covered that case). The shader reads
a channel's past values before storing them, so the patch allows the exact-overlap case for batches up to 64 tokens,
keeps the unfused path for larger batches, and adds 51 test cases for it (SHORT_CONV self-check: 121/121).

Output check for the patch (256 tokens, temperature 0, comparing per-token probabilities with `bench/probe_tokens.py`
and `bench/compare_probes.py`): the patched build writes the same first 92 tokens as the unfused build, then differs
at a near-tie (" best" 36.9% vs " m" 36.2%). Vulkan-unfused vs ROCm differ at exactly the same token by the same
amount, and the patched build matches ROCm for all 256 tokens. So it is correct within the normal numerical variation
between backends, but not character-identical to the unfused Vulkan build.

**Our second patch** (`patches/0002-vulkan-wider-workgroups-for-depth-mix-and-loop-ctrl.patch`): the fused depth-mix
kernel was the slowest of the five (~15 µs per launch). It ran as one group of 256 parallel workers, each walking
through 9 values one after another and waiting on memory each time. Raising the group to the card's maximum of 1,024
workers cuts that to 3 rounds (~10 µs per launch). Same change for the first loop-controller kernel (little effect).

| Setup | Our patch 1: read / write | + patch 2 |
|---|---|---|
| AMD alone, 8K | 943 / 62.1 | **925 / 64.8** |
| 2 layers on NVIDIA, 32K | 766 / 59.8 | **755 / 61.7** |
| 4 layers on NVIDIA, 131K | 659 / 57.0 | **658 / 57.6** |
| 6 layers on NVIDIA, 196K | 578 / 45.9 | **574 / 46.0** |

Writing is up to 4% faster; reading is 1–2% slower (the wider groups cost a little on large batches). Output is
identical to patch 1's. All fused-op self-checks still pass.

**Expert-selection merge** (open upstream PR #32957 by Jeff Bolz, one commit; two conflicts with the PR #33116 code
resolved by hand, keeping both sides): merges Inkling's expert-selection chain (score the 128 experts, sigmoid, bias,
pick the top 8, normalise and scale their weights) into one kernel, and lets the sum of the 8 expert results run as
one `MULTI_ADD`. Launches per token: ~2,600 → ~2,250. Self-check: TOPK_MOE 694/694 (includes a case labelled
"Inkling 2 Mini").

| Setup | Before: read / write | + expert-selection merge |
|---|---|---|
| AMD alone, 8K | 925 / 64.8 | **920 / 67.5** |
| 2 layers on NVIDIA, 32K | 755 / 61.7 | **755 / 64.0** |
| 4 layers on NVIDIA, 131K | 658 / 57.6 | **659 / 61.5** |
| 6 layers on NVIDIA, 196K | 574 / 46.0 | **576 / 48.1** |

With this build the written text is again identical to the unfused Vulkan build's (the same near-tie falls the other
way).

#### Steady-clock re-measurement (2026-11-28 evening, `perf-mode on`)

All earlier tables in this section were measured while the AMD card's clock was flipping (§6.4a), so each old
number may come from the slow or the fast mode. These are the numbers to use from now on. Build `llama.cpp-fusion`,
three runs each, the runs now agree within 0.3 tok/s.

| Setup | Old: read / write | Steady: read / write | Memory after load (NVIDIA / AMD, MiB) |
|---|---|---|---|
| AMD alone, 8K | 920 / 67.5 | **939 / 69.5** | 4 / 15,844 |
| 2 layers on NVIDIA (`-ts 2,47`), 32K | 755 / 64.0 | **777 / 65.8** | 1,350 / 15,166 |
| 4 layers on NVIDIA (`-ts 4,45`), 131K | 659 / 61.5 | **670 / 63.1** | 2,506 / 15,928 |
| 5 layers on NVIDIA (`-ts 5,44`), 131K | new | **626 / 62.0** | 3,084 / 15,349 |
| 6 layers on NVIDIA (`-ts 6,43`), 131K | new | **585 / 60.4** | 4,822 / 14,498 |
| 6 layers on NVIDIA (`-ts 6,43`), 196K | 576 / 48.1 | **584 / 60.4** | 5,408 / 15,642 |

With a prompt of 103,065 tokens loaded (context 131072, 200 tokens written):

| Layout | Read / write |
|---|---|
| `-ts 5,44` (no full-attention layer on the NVIDIA card) | **375 / 50.5** |
| `-ts 6,43` (full-attention layer 5 on the NVIDIA card) | **336 / 43.7** |

What this changes:

- **196K context now writes at 60.4 tok/s** on the standard test (`-ts 6,43`, three runs 60.3–60.6). That is the
  owner's goal of 2026-11-28 (196K context and 60 tok/s), reached with very little room to spare.
- Speed still falls as the context fills: with 103K tokens loaded, 50.5 (five layers on NVIDIA) or 43.7 (six).
  Keeping the full-attention layer 5 off the NVIDIA card is worth +16% write and +11% read there.
- **The NVIDIA card is a much smaller brake than it looked.** At short context each layer on it costs only about
  0.35 ms per token (69.5 → 60.4 tok/s for six layers). The earlier figure of 1.3 ms per layer was mostly the AMD
  card's slow mode.
- Work is cut into exactly three pieces per token (processor lookup, NVIDIA, AMD): no detours
  (`GGML_SCHED_DEBUG=1 -v`).
- NVIDIA clock lock: +2.5%. `GGML_CUDA_DISABLE_GRAPHS` / `..._FUSION`: see the NVIDIA checks in `bench/results.md`
  (measured before the clock fix).

#### ROCm against Vulkan, re-measured with steady clocks (2026-11-28 night)

| Setup | ROCm (stock build): read / write | Vulkan (current patched build): read / write |
|---|---|---|
| AMD card alone, 8K | 1,086 / 43.6 | 940 / **74.3** |
| Both cards, 6 layers on NVIDIA, 131K | 639 / 41.5 | 585 / 60.4 before patches 3–4, about 64 with them |
| Both cards, 6 layers on NVIDIA, 196K | does not start (out of memory on the AMD card) | 594 / 63.9 |

- ROCm **reads 9–15% faster** but **writes 35–41% slower**, and needs more memory: at 196K its working space is
  1.5 GB against Vulkan's 0.7 GB, so the 196K layout does not fit.
- The old ROCm number was right. Under ROCm the card is 97% busy at 2,600 MHz, so its clock never flipped.
- ROCm already uses upstream's merged small steps (worth +30% write: 33.5 → 43.6) and recorded launches (+10%:
  39.4 → 43.6). It has no detours to the processor.
- Why it is slower at writing: each small launch costs roughly 6 µs on ROCm against 2 µs on Vulkan (estimate).
  To match Vulkan it would need about three times fewer launches.
- Earlier tables in this section that show ROCm close to Vulkan for writing compared it with the old, slower
  Vulkan build and with the AMD clock flipping.

### 6.5a Goal: 196K context and 60 tokens per second (set by the owner 2026-11-28)

<!-- GOAL-STATUS-START -->
**State when the project was parked (2026-11-28 night): reached with margin.** At 196608 context the standard
test gives **65 tok/s** writing and 590 reading (`perf-mode on`, branch `test-loads4`, layers 18–22 on the
NVIDIA card; the old layout `-ts 6,43` gives 595 / 65.1). Steps: 48 (morning) → 60.4 (AMD clock held) → 62.9
(faster depth-mix shader) → 64.3 (faster norm shader) → 64.8 (expert step setting). Speed always falls as
the context fills, because every new token has to look at all earlier ones: with 100K tokens loaded 52.6
(old layout 45.7), and with 189,865 tokens loaded the old layout wrote at 34.9 (measured before patches 3–6;
the new layout has not been measured that full).
<!-- GOAL-STATUS-END -->

The command for the old layout (the best one is in §6.0):

```bash
/ai/llama.cpp-fusion/build-cuda-vulkan/bin/llama-server -m /ai/models/Inkling-2-Mini-UD-Q4_K_M.gguf \
  --device CUDA0,Vulkan0 -ts 6,43 -ngl all --split-mode layer -c 196608 \
  -ctk q8_0 -ctv q8_0 -fa on --load-mode none -t 6 -tb 20 -b 512 -ub 512 --jinja --parallel 1
```

What was found on the way (numbers in `bench/results.md`):

- **Memory at 196K.** AMD card: 11.9 GB model, 2.9 GB context memory, 0.7 GB working space. NVIDIA card: 3.5 GB
  model, 0.4 GB context memory, 1.4 GB working space. The working space is mostly the attention mask (batch x
  context), which is why the full-attention layer 5 is expensive on the small card.
- **Five layers on the NVIDIA card (`-ts 5,44`) at 196K** writes at 62.4 but only fits with `-ub 256` (reading
  drops to 467) and leaves 128 MiB free on the AMD card: not safe. With `-ub 512` it spills into system RAM
  (133 read / 49.5 write).
- **Each layer on the NVIDIA card costs about 0.36 ms per token** (0.66 ms per layer step against 0.30 on the AMD
  card). Six layers cost 2.2 ms of a 16.6 ms token.
- **AMD side, per token:** big matmuls 7.7 ms (already near the card's memory speed), about 2,000 small launches
  5.3 ms. The slowest small steps are the depth mix (1.09 ms, 10 µs per launch), the loop controller (0.67 ms)
  and the weight norm (0.65 ms). A small launch gets slower with every memory read a worker issues in a row.
- **Done:** two shaders rewritten so that one memory read brings four numbers and a group of 1,024 workers covers
  a row in one round: depth mix 10.1 → 4.5 µs per launch (patch 3), norm with weight 4.7 → 1.9 µs (patch 4).
  What was learned: the time of a small launch follows the number of reads one worker makes in a row; the driver
  does not merge four neighbouring single reads; keeping many loaded values in a local array is slow.
- **196K filled almost completely works** (189,865 tokens): no failure, NVIDIA 5,422 MiB and AMD 15,713 MiB in use.
- **Still open:** the loop controller (0.67 ms per token) with the same recipe; a per-layer device map so that
  only layers without full attention sit on the NVIDIA card (better speed when the context is full, room for
  262K); ROCm for writing (see the note on the ROCm research in §6.8).

### 6.6 Draft model (speculative decoding)

- File: `/ai/models/dspark-Inkling-2-Mini-Q8_0.gguf` (0.5 GB, from `unsloth/Inkling-2-Mini-GGUF`, folder
  `Mainline_Support/`; checksum verified). The other Unsloth draft files do not load on mainline llama.cpp.
- Flags: `-md /ai/models/dspark-Inkling-2-Mini-Q8_0.gguf --spec-type draft-dspark -ngld 99 -ctkd q8_0 -ctvd q8_0 --spec-draft-n-ubatch 64 --spec-draft-n-max 3`.
  Without the last three memory-saving flags it needs ~2 GB of card memory and can overflow the AMD card (read
  collapsed to 103); with them ~0.9 GB.
- Realistic chat test (6 layers on NVIDIA, 131K), write speed:

| Randomness (temperature) | No draft | Draft, 3 ahead |
|---|---|---|
| 1.0 (publisher default): overall | 37.1 | 33.8 (slower) |
| 0.2: rewriting code | 38.2 | 50.1 |
| 0.2: new code | 36.5 | 39.7 |
| 0.2: explanations | 36.6 | 31.1 |

- Conclusion: useful only as a switchable preset for edit-heavy coding at low temperature. `--spec-draft-sampling probabilistic`
  was slower here. Do not pin the draft to one device.

### 6.7 Where the time goes (AMD card, Vulkan, `GGML_VK_PERF_LOGGER=1`)

- Each token is one uninterrupted piece of work on the card (2 graph splits: a tiny CPU embedding lookup, then
  everything on `Vulkan0`).
- While writing, the card is at full clock (2685 of 2720 MHz), 90–99% busy, ~225 W. Power-profile tweaks are not a lever.
- **Writing, before fusion:** ~21 ms per token; big matmuls 41% (they already run at 64–81% of the card's 576 GB/s
  memory bandwidth); **~5,000 small operations at ~2 µs each take 59%**.
- **Writing, after fusion:** ~18 ms per token, ~3,600 launches; small operations still 52%. The DEPTH_MIX, LOOP_CTRL,
  L2_CLIP and SITU fusions fire; **SHORT_CONV does not** (192 plain `SSM_CONV` launches per token remain).
- **Writing, after our short-conv patch:** ~15.8 ms per token, ~2,600 launches; small operations 45%. All five
  fusions fire. Largest remaining groups per token: fused DEPTH_MIX 1.65 ms (120 launches at ~14 µs, the slowest
  fused kernel), fused LOOP_CTRL 0.70 ms, RMS_NORM_MUL 0.69 ms (152 launches), fused SHORT_CONV 0.43 ms, CONT 0.40 ms
  (200 launches), then SCALE, SIGMOID, SET_ROWS, MUL at ~100 launches each.
- **Writing, after our second patch:** ~15.4 ms per token; small operations 43% (6.7 ms). Of that, the five fused
  kernels take 2.7 ms and ~1,900 still-unfused small launches take ~4.0 ms: RMS_NORM_MUL (152 per token), CONT (200),
  SCALE (101), SIGMOID (96), SET_ROWS (96), MUL (106), and the per-layer attention-prep and expert-router chains
  (five small matmuls, ARGSORT, PAD, SUM_ROWS, DIV at 48 per token each).
- **Writing, after the expert-selection merge:** ~14.6 ms per token, ~2,250 launches; small operations 41%
  (5.9 ms). Largest unfused groups left: RMS_NORM_MUL (152 per token, 0.68 ms), CONT (200, 0.42 ms), SET_ROWS (96),
  the expert-score matmul (48, 0.20 ms), the relative-bias table matmul (48, 0.19 ms), MUL (106), the sink
  projection (48), PAD (48), and the four small KV-rotation matmuls per layer.
- **Long context (2026-11-28, current best build, 6 layers on NVIDIA, 196K layout, 103K tokens in context):**
  read 303, write 30.2 (33.2 ms per token). Of that, the AMD card's 42 layer steps take ~20 ms: attention over the
  context 4.0 ms, expert matmuls 4.5 ms, attention-weight matmuls and output head 4.2 ms, small steps 8.0 ms. The
  NVIDIA card's 6 layer steps take the other ~13 ms (they take ~8 ms at short context).
  - The AMD card's full-attention kernel reads the 8-bit cache at ~490 GB/s, about 86% of the card's memory speed
    (456 µs per full-attention step at 103K). There is little left to gain there.
  - The NVIDIA card is the weak point at high context: ~1.3 ms per layer step against ~0.31 ms on the AMD card, and
    its one full-attention layer (layer 5) adds ~5–6 ms per token at 103K.
  - Reading a long prompt is 71% attention late in the prompt, so it is bound by memory speed; the practical lever
    is not re-reading (prompt cache settings), not a faster kernel.
- **NVIDIA card, first checks (6 layers on it, short context):** while writing, the GTX 1660 SUPER is busy only
  18–19% of the time, at 1530 of 2100 MHz, ~42 W of 125 W, state P2, PCIe gen 3 x4. Turning CUDA graphs off
  (`GGML_CUDA_DISABLE_GRAPHS=1`) changes nothing (47.5 vs 47.6 write); turning the CUDA fusions off
  (`GGML_CUDA_DISABLE_FUSION=1`) costs about 3% (46.1). So the card's share of the token time is mostly not
  arithmetic: it is launch overhead, the hand-over between the two cards, and a card that never reaches full clock.
- Lesson: a kernel that does a reduction inside one work group is bound by memory round trips per worker, not by
  arithmetic. Fewer sequential steps per worker (wider groups, or loads issued together) is what speeds it up.
- **Reading a 508-token batch:** NVFP4 expert matmuls 40%, attention 12%, other big matmuls ~15%, small operations ~32%.
  llama.cpp's Vulkan backend has no integer-dot shader for NVFP4 (it converts to 16-bit floats first).

### 6.8 Research conclusions (from web research; items marked * are not verified here)

- Ceiling for this card on Inkling: ~160 write in theory, ~90–115 realistic; read ~1,800–2,200 realistic.*
- The GTX 1660 SUPER cannot add speed (transfers cancel the gain; every split measured slower). It only adds memory
  for context. The CPU cannot help with writing either.
- A ROCm-only fork for newer AMD cards (`Makdok/llama.cpp-inkling2-amd`) reports 42 → 92 write by fusing nearly
  everything.* Its write-path fusions do not need the matrix hardware this card lacks; useful as a blueprint.
- Other engines: Strata (ROCm/CUDA only, no Vulkan, RX 6000 build "not tested on a real card", cannot mix vendors),
  RustingStrata (Rust, Vulkan, supports Inkling's loop and NVFP4, untested on this card generation), colibri
  (C + Vulkan, claims both our models), RedStrata (ROCm, RX 6800: 1467 read / 66.8 write with a Q4_0 file).* None is a
  drop-in for an AMD + NVIDIA pair.
- tandem.cpp (ROCm/CUDA only, one large patch on an October llama.cpp): relevant for Qwen3.8-Flash-Next, not for Inkling.
- TokenWing (`runmyai/tokenwing`, MIT, a llama.cpp fork, first release 18 Nov 2026):* keeps the experts of a
  mixture-of-experts model on the NVMe drive, guesses which ones the next layers need, loads those early and caches
  the busy ones in RAM and VRAM ("expert streaming"). It is for models **bigger than RAM + VRAM**. Not useful for
  Inkling 2 Mini here: the model already fits in VRAM; its Inkling support is three unmerged pull requests (#61,
  #63, #64) tied to another file format ("WV") with CUDA kernels for RTX 30-series and newer only; its GPU expert
  cache is reported not to work on Vulkan.* Its own streaming numbers for Inkling are ~20 write.* Possible later use:
  a model bigger than 68 GB (Qwen3.8-Flash-Next, 84 GB file) through its ROCm package, expected 10–20 write
  (an independent test on 2x RTX 3060 got 6.5–17).* It sends one usage record per day and checks for updates unless
  `TOKENWING_NO_STATS=1` and `TOKENWING_NO_UPDATE_CHECK=1` are set.* Ideas worth keeping for our own engine: run a
  whole prompt through one layer at a time; let the card write the chosen expert numbers straight into shared host
  memory; a tool that counts which experts are used most.
- Checked here after the TokenWing report: our Inkling file has **no built-in draft head** (no MTP tensors among
  its tensor names), so the separate DSpark file stays the only draft option.
- ROCm for writing (web research 2026-11-28, not tested here):* the fork `Makdok/llama.cpp-inkling2-amd` merges
  Inkling's small steps in the CUDA/ROCm code and reports 53 → 89.5 tok/s on an RX 7900 XTX. Its write-path merges
  are plain code that should also run on this card generation, but they are switched on only for newer AMD
  cards; `GGML_CUDA_INK2_ANY_AMD=1` opens them, and then its parts for prompt reading (which need hardware this
  card lacks) must be switched off by hand (`GGML_CUDA_INK2_GATE_PP=0 GGML_CUDA_INK2_MOE_F16=0
  GGML_CUDA_INK2_MOE_F16_Q=0 GGML_CUDA_INK2_MOE_FFN=0`). Nobody has reported running it on an RX 6000 card or on
  Linux. Upstream already merged a smaller set of the same merges (PR #33060, in our base). First step when we
  pick this up: measure our stock ROCm build again with the clocks held. **Done 2026-11-28 night: 1,086 read /
  43.6 write against Vulkan's 940 / 74.3 (§6.5).** The fork reports about 1,215 launches per token; with this
  card's slower memory that would be roughly 68–70 tok/s here (our estimate, not measured), so no clear gain
  over the current Vulkan build for writing. Trying the fork on the AMD card alone is about half a day.
- Upstream PR #33058 (split looped models by the layers that hold weights) is still open. It does not help this
  box: the best layout already has no full-attention layer on the NVIDIA card (see §6.5).
- Driver side: no newer Mesa feature helps compute on this card; a software stand-in for cooperative matrix would be
  far slower; AMDVLK is discontinued.
- Other models at or above the Inkling coding baseline that fit here: only Qwen3.8-27B (already on disk, equal on
  published scores).* Qwen3.6-35B-A3B and Ornith 1.5 score below the baseline.*
- Checked 29 Nov (owner asked): Ternary Bonsai 2.5 27B (PrismML, 24 Nov, `prism-ml/Ternary-Bonsai-2.5-27B-GGUF`,
  Apache 2.0) is Qwen3.8-27B squeezed to 1.76 bits per weight (5.93 to 7.67 GB). Below the baseline: by PrismML's
  own numbers it keeps 90% of full Qwen3.8-27B on agentic coding (SWE-bench Verified 75.6, Terminal-Bench 2.1 60.1,
  DeepSWE 27.0; the Inkling card gives Inkling 79.2 / 71.6 / 48.2), so it is a weaker copy of a model already on disk.
  Only its `Q2_0` file (7.67 GB) runs here: our builds already have the Bonsai support (#29600), Q2_0 kernels and the
  Vulkan Hadamard kernels (#29772). The smaller packings (PTQ1_0, PQ2_0) need PrismML's fork, which has CUDA, Metal
  and SYCL kernels only. Downloaded 29 Nov 19:58, all checksums OK (owner's choice): `Q2_0`, `Q2_0-mtp` (the same
  model plus PrismML's MTP draft head) and `mmproj-BF16` (image input), 16.5 GB, in
  `/ai/models/Ternary-Bonsai-2.5-27B/`. Not tested yet. Its download script was removed afterwards (copy
  `server/queue-bonsai25.sh`, log `/ai/models/queue-bonsai25.log` kept).
- Quality of the current Inkling file: mostly native precision; Unsloth reports divergence ~0.011 against their 8-bit
  version.* A 17.6 GB ggml-org file keeps all experts native with everything else 8-bit.*

### 6.9 Known behaviours and pitfalls found today

- **Card numbering changes between boots.** After a power-off and start on 2026-11-28 15:12 the two Vulkan
  devices swapped numbers and `/sys/class/drm/card0` / `card1` swapped too. Fixed by `VK_DRIVER_FILES` (see the
  note at the top); scripts find the AMD card's status files by vendor id `0x1002`, not by card number.
- **The AMD card's clock flips between a slow and a fast mode on `auto`** (48 vs 62 tok/s for the same work).
  Every measurement made before 2026-11-28 evening can come from either mode, so small differences between old
  results mean nothing. Run `/ai/models/perf-mode on` before measuring or working (§6.4a).
- Reading the AMD card's settings files (`pp_dpm_sclk`, `power_dpm_force_performance_level`, ...) while the card
  is asleep fails with "Device or resource busy"; they are readable while it works or with `perf-mode on`.
- A Python script started from another script buffers its output when it writes to a pipe; use `python3 -u`
  when the timing of its lines matters (this produced one wrong table during the clock hunt).
- The AMD card runtime-suspends 5 s after last use (`power/control = auto`). Its VRAM contents are then moved into
  system RAM and moved back on the next request: slow first response after a pause. `mem_info_vram_used` shows ~16 MiB
  while suspended. `perf-mode on` keeps it awake until the next restart; permanent fix: `amdgpu.runpm=0` or a udev rule setting
  `power/control=on`.
- `RADV_PERFTEST=nogttspill` makes an over-full preset fail instead of silently overflowing into system RAM.
- This build has no `--mlock`; use `--load-mode mlock`.
- Never run `pkill -f <script name>` over SSH: it also kills the shell running it. Use `pkill -x curl` or a
  bracket pattern such as `pkill -f "[l]lama-server --port 9941"`.
- Do not start a new test while an earlier one still has requests running: a leftover test server keeps the
  NVIDIA card's memory and the next start fails with a CUDA out-of-memory error. `bench/start-test.sh` now stops
  any leftover on the test port first.
- The internet line tops out at ~12 MB/s; parallel connections do not help.
- `ccache` is active in all builds. Separate test folders miss the cache on their first build; set `CCACHE_BASEDIR=/ai` and `CCACHE_NOHASHDIR=true` for full builds so worktrees share results.
- A passing `test-backend-ops` run does not prove a fusion is used in the real model: confirm with `GGML_VK_PERF_LOGGER=1` that the fused name (for example `INKLING2_SHORT_CONV`) appears.

### 6.10 Next steps

The current list is in **§6.0** ("What to do next"). The list that stood here during the work is finished or
moved there: SHORT_CONV merge (done), wider work groups (done), expert selection merge (done), high-context
work (done: clocks, split check, clock lock, layer placement), re-measure ROCm with steady clocks (done),
integer NVFP4 shader (open, §6.0 item 4), Qwen3.8-Flash-Next (open, own hand-over file), ROCm engine (§6.0
item 5), daily presets (§6.0 item 1).
