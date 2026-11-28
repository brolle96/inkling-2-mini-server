# Inkling 2 Mini server

Tuning work for one home AI server: getting the most out of an AMD Radeon RX 6950 XT (16 GB) plus an
NVIDIA GTX 1660 SUPER (6 GB) for large local models, with Inkling 2 Mini as the main model.

The end goal is custom software for this one machine. So far that means a patched llama.cpp.

## Where things stand

| | Read (tokens/sec) | Write (tokens/sec) |
|---|---|---|
| Original setup | 65 | 14 |
| Patched llama.cpp, AMD card alone | 943 | 62 |
| Patched llama.cpp, both cards (more context) | 578–766 | 46–60 |

The full story, all measurements and the next steps are in [GUIDE.md](GUIDE.md), section 6.

## What is in here

| Path | What |
|---|---|
| [GUIDE.md](GUIDE.md) | The server's setup guide and the running work log. Edited on the server at `/ai/GUIDE.md`, mirrored here. |
| [bench/](bench/) | Speed and correctness tests, and every result so far ([bench/results.md](bench/results.md)). |
| [patches/](patches/) | The changes to llama.cpp, as patch files on top of one upstream commit. See [patches/README.md](patches/README.md). |
| [server/](server/) | Copies of the server's own config files (`models.ini`, `run-server`, `build-all.sh`). No keys. |
| [scripts/](scripts/) | Helpers that talk to the server over SSH. |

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

Recreate the patched llama.cpp tree on the server in a new folder:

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
