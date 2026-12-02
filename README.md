# Inkling 2 Mini server

Tuning work for one home AI server: getting the most out of an AMD Radeon RX 6950 XT (16 GB) plus an
NVIDIA GTX 1660 SUPER (6 GB) for large local models, with Inkling 2 Mini as the main model.

The end goal is custom software for this one machine. So far that means a patched llama.cpp.

## Where things stand

Parked on 2026-11-28. To continue, read [GUIDE.md](GUIDE.md) section 6.0 ("Where we stopped and how to continue").
For the next model, Qwen3.8-Flash-Next, read [docs/next-session-qwen3.8-flash-next.md](docs/next-session-qwen3.8-flash-next.md).

Inkling 2 Mini, tokens per second:

| | Read | Write |
|---|---|---|
| Original setup (262K context) | 65 | 14 |
| Patched llama.cpp, AMD card alone, small context | 940 | 74 |
| Patched llama.cpp, both cards, 196K context | 590 | 65 |
| Same, with 100,000 tokens already loaded | 336 | 53 |

What made the difference, in order: experts back on the card (one upstream fix), merged small steps on Vulkan,
the AMD card's clock held steady (it was flipping between a slow and a fast gear), faster shaders for two small
steps, and keeping the full-attention layers off the slow NVIDIA card.

**Since 2 Dec 2026 one router serves every model on its fastest engine** (service `ai-router`, started at boot):
pick a model in OpenCode and the server switches by itself. On the server, `ai` shows what is loaded and
`ai load <name>` switches by hand. The menu is [server/models.ini](server/models.ini); how it works is in
[GUIDE.md](GUIDE.md) sections 4.3 and 6.0e. After adding a model to the menu, refresh OpenCode's list:

```bash
python3 scripts/sync-opencode-models.py
```

## What is in here

| Path | What |
|---|---|
| [GUIDE.md](GUIDE.md) | The server's setup guide and the running work log. Edited on the server at `/ai/GUIDE.md`, mirrored here. |
| [bench/](bench/) | Speed and correctness tests, and every result so far ([bench/results.md](bench/results.md)). |
| [sources/](sources/) | The source code of both engines with our patches applied, ready to build: `sources/llama.cpp` (llama.cpp `8e23278c7` + the patches below; identical to the build that runs on the server) and `sources/tokenwing` (TokenWing `2397632` + `patches/tokenwing`). Each starts as the unchanged upstream snapshot, followed by one commit per patch. Both are MIT-licensed; see the `LICENSE` in each folder. |
| [patches/](patches/) | The changes to llama.cpp, as patch files on top of one upstream commit. See [patches/README.md](patches/README.md). |
| [server/](server/) | Copies of the server's own files: the router's menu (`models.ini`), `run-server`, the boot services (`ai-router.service`, `ai-perf-mode.service`), the `ai` command, the engine starters (`engines/`), the launcher scripts, `build-all.sh`, `perf-mode.sh`. No keys. |
| [scripts/](scripts/) | Helpers that talk to the server over SSH. |
| [docs/](docs/) | Hand-over notes for follow-up work. |

## Using the scripts

The scripts need to know how to reach the server. Set these once per shell:

```bash
export AI_SERVER=root@your-server
export AI_SERVER_KEY=~/.ssh/your_key   # optional
```

Refresh the mirrored guide and config files from the server:

```bash
scripts/pull-from-server.sh
```

The patched sources are in `sources/`, so a clone of this repository is enough to build the engines. On the server,
as a normal user, `scripts/build-engines.sh` builds both with the options of the running builds (`--dry-run` shows
the commands, `llama` or `tokenwing` builds one). To recreate the
patched llama.cpp tree on the server from the patch files instead, in a new folder:

```bash
scripts/make-llama-tree.sh /ai/llama.cpp-new
```

Run the fixed speed test against a running test server (port 9941 on the server):

```bash
ssh $AI_SERVER 'python3 -I - --port 9941' < bench/bench.py
```

## What is deliberately not in here

- The server's API key file.
- Model files.
- The server's address.
