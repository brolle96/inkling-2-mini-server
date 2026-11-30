# Tools for one written token of Inkling 2 Mini (30 Nov 2026)

All of them run on the server against a test server on port 9941 (`bench/start-test.sh`); for the daily port pass
`9931` and `KEYFILE=/ai/models/api-keys.txt`.

| File | What it does |
|---|---|
| `quick_probe.py` | ms per written token at 9,000 tokens of context: greedy, default sampling, greedy |
| `mode_probe.py` | N requests in a row with the main thread's processor time, its cores and the card clocks: for the slow state |
| `mode_probe2.py` | the same with the AMD card's clock every 2 ms and the processor's sleep states |
| `vk_levels.py` | offline: from a dumped token graph, the barriers of the present order and the minimum (dependency levels) |
| `layer_bytes.py` | per layer of a GGUF file: size of its weights and what one token reads from it |
| `membench.cu` | what the GTX 1660 can read per second in one kernel, and what a kernel launch costs (`nvcc -O3`) |

`test-patches/` are measuring switches for the engine tree, not part of the build. Apply to a copy, measure, restore:

- `sync_test_patch.py`: `GGML_VK_TEST_COUNT=1` prints steps and barriers per graph, `GGML_VK_TEST_FORCE_SYNC=1`
  puts a barrier before every step (gives the cost of a barrier).
- `vk_dump_patch.py` (after the one above): `GGML_VK_TEST_DUMP=<file>` writes one token graph for `vk_levels.py`.
- `cuda_profile_patch.py`: `GGML_CUDA_TEST_PROFILE=1` with `GGML_CUDA_DISABLE_GRAPHS=1` times every step on the
  GTX 1660, each one waited for.
