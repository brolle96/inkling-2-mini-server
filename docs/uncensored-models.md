# Uncensored versions of the models we care about

Researched 2026-11-28. All quality numbers are the uploaders' own claims. Nothing tested yet.

**Download queued 2026-11-28 21:30** (the user chose the Inkling and Flash-Next picks below):
`/ai/models/queue-uncensored.sh` (copy in `server/queue-uncensored.sh`) waits for `fetch-q4.sh` to finish, then
fetches `/ai/models/Inkling-2-Mini-Heretic-UD-Q4_K_M.gguf` and the three parts in
`/ai/models/Qwen3.8-Flash-Next-Uncensored-IQ4_XS/`, each checked against the SHA-256 that Hugging Face lists.
Progress: `tail /ai/models/queue-uncensored.log`. Re-running the script resumes where it stopped.

Server limits used here: 22 GB on the cards + about 45 GB of system memory, 1.2 TB free disk, about 12 MB/s
download (about 43 GB per hour). Our llama.cpp is build 12826 (2026-11-27), so it is new enough for every
mainline file below (the cards ask for b11540 to b12600, or the qwen4exp support from PR #27742).

Coding rule: Inkling 2 Mini is the minimum. The two uncensored files already on the server
(`Qwen3.6-35B-A3B-uncensored-heretic`, `Ornith-1.5-35B-A3B-Abliterated`) are below that line.

## Recommended picks

| Model | Repo | File | Size | Download time | Why |
|---|---|---|---|---|---|
| Inkling 2 Mini | `JoaoZaokk/Inkling-2-Mini-Heretic-GGUF` | UD-Q4_K_M | 16.6 GB | ~25 min | Same size as our `Inkling-2-Mini-UD-Q4_K_M.gguf`, so it is probably the same layout (native NVFP4 experts). If it is, our tuned 196K setup should fit. Best published numbers (KLD 0.036, Python pass@1 unchanged). Not checked: whether it loads on mainline llama.cpp. |
| Qwen3.8-Flash-Next | `AtomicChat/Qwen3.8-Flash-Next-Uncensored-GGUF` | IQ4_XS (3 parts) | 85.3 GB | ~2 h | Nearly the same size as our 83.6 GB file (lookup table 32 GB in its own part), but 3.86 bits on average instead of 2.5 to 4.5. MMLU 87.3% to 86.8%, mean KLD 0.113. Loads on mainline. Can be merged and repacked for TokenWing like our current file. |
| Qwen3.8-27B | `0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF` | Q4_K_M | 16.5 GB | ~25 min | Same size as our `Qwen3.8-27B-UD-Q4_K_M.gguf`. Base edit claims KL about 0.0085 and 0 to 1 refusals out of 100. |

## Other options, and why they come second

Inkling 2 Mini:
- `Abiray/Inkling-2-Mini-Uncensored-GGUF`: Q4_K_S 16.1 GB, Q4_K_M 17.5 GB, plus Q3_K_M to Q8_0. It is stated to run on
  mainline llama.cpp. The experts are re-quantized to ordinary K-quants (not native NVFP4). That means no `.scale`
  tensors, so it might also run fast on the stock daily build (untested). The Q4_K_M is 0.9 GB bigger than ours and may not fit 196K.
  MMLU 78.95% to 79.47% (measured on the unquantized version).
- `kelsey1337/...-Maya-GGUF`: needs the Maya engine (CUDA only). Skip.
- `mradermacher/Inkling-2-Mini-Heretic-GGUF`: Q2_K to Q8_0, not looked at in detail.

Qwen3.8-Flash-Next:
- `orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF`: IQ3_XXS 85.2 GB, IQ4_XS 97.5 GB, and more. Gated: you have to accept
  its terms on Hugging Face yourself and use a token. Claims to stay within ±2 points of base on MMLU-Pro and GSM8K.
- `huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-v2-GGUF`: swift-IQ3_S 83.7 GB, UD-IQ4_XS 93.7 GB. Most downloaded
  (1.2M a month) but publishes no quality numbers.
- `spiritfather/Qwen3.8-Flash-Next-heretic-2-i1-GGUF`: 111 GB and up (lookup table kept at 8 bits). Too big for memory.
- `windowsxp811203/Qwen3.8-Flash-Next-Abliterated-GGUF`: 119 GB and up, gated, card says it needs a patched llama.cpp.
  Downloads from before 2026-09-17 have sparse attention silently off.

Qwen3.8-27B:
- `mlasli/Qwen3.8-27B-Heretic-Uncensored-*-GGUF` (IQ2_M 9.8 GB to Q8_0 28 GB): its card says thinking must be off,
  which is bad for coding.
- `0bserverx/Qwen3.8-27B-Heretic-GSQ-RCO-GGUF`: only up to IQ3_S (11.8 GB). 3-bit, so below our quality line.
- `huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF`: not looked at in detail.

DeepSeek V4.1 Flash 1017 (not recommended, same reason we skipped the normal version):
- `huihui-ai/Huihui-DeepSeek-V4.1-Flash-1017-abliterated-GGUF`: UD-IQ1_S 233 GB, UD-IQ1_M 250 GB. No quality numbers.
- `AtomicChat/DeepSeek-V4.1-Flash-1017-Uncensored-GGUF`: IQ1_M 250 GB (MMLU 85.6% to 81.8%, failed their own quality
  check), Q2_K 335 GB (MMLU unchanged, KLD 0.10).
- `audreyt/DeepSeek-V4.1-Flash-Abliterated-GGUF`: 366 GB files, Mac (Metal) only. Cannot run here.
- 1 to 2 bits, 5 to 8 hours to download, expected 2 to 4 tok/s here.

### DeepSeek V4.1 Flash 1017, second round (2026-11-28 evening)

The user chose **`Abiray/DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-Coder-GGUF`** (queued by
`/ai/models/queue-deepseek-coder.sh`, copy in `server/queue-deepseek-coder.sh`, log `queue-deepseek-coder.log`;
it waits for the other two download scripts). Facts from its card and its parent (ISTA-DASLab Coder):
- 192 of 384 routed experts kept per layer, chosen for code, tool use and long context. IQ2_XXS (GSQ-RCO), about
  1.05 bits per weight. 5 model parts (72.1 GB) + `DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf` (110.6 GB, must be found as part
  00006: the script makes that link). Mainline llama.cpp b11870 or newer.
- ISTA's scores, Coder vs the full model: SWE-bench Verified 77.0 vs 81.2, LiveCodeBench v6 88.6 vs 89.7. ISTA calls it
  experimental and says general (non-coding) use is weaker.
- Uncensored by copying 82 dense tensors from AtomicChat's uncensored model; refusals 86.4% to 0% (Abiray's own claim).
- My estimate: 72 GB without the lookup table, so only about 12 GB has to come from the SSD; roughly 5 to 10 tok/s.
  Not measured. No card says whether Vulkan or ROCm runs this architecture.

Other repos seen in this round: `Abiray/...-GSQ-RCO-IQ2_XXS-GGUF` (unpruned, 138.6 GB + the same 110.6 GB lookup table,
identical checksum; KLD 0.0095 vs its parent), `hsmorikawa` and `10exdev` (ungated copies of orcarouter's Mix files),
`patrickbdevaney/...-REAP192-GGUF` (91.9 GB, pruned, not uncensored), `Baekpica/...-UNCENSORED-VQ-GGUF` (1.6-bit VQ,
needs a CUDA-only engine).

**4-bit options.** The model's routed experts are stored in native 4-bit (MXFP4), so a 4-bit file is close to the
original, and every one is 445 to 500 GB. About 330 to 390 GB of that is not the lookup table, five to six times our
memory. Limit from the SSD (4,300 MiB/s, section 1.5 of `qwen3.8-flash-next-research.md`): **under 1 tok/s**, my
estimate. Download about 10 to 12 hours each. Disk after the queued downloads: about 900 GB free, room for one.

| Option | Size | Engine | Notes |
|---|---|---|---|
| `unsloth/DeepSeek-V4.1-Flash-1017-GGUF` UD-Q4_K_XL + `AtomicChat` LoRA (`lora/DeepSeek-V4.1-Flash-1017-Uncensored-LoRA.gguf`, 0.5 GB) | 501 GB | Mainline (Unsloth's files, AtomicChat tested on master) | Run with `--lora-scaled <file> 2.0`. LoRA measured only on UD-Q2_K_XL (refusals 0%, MMLU +0.55, 20/20 tool calls); card says it works on any file of about 2 bits or more. Keeps a clean base model too. |
| `mrfakename/DeepSeek-V4.1-Flash-1017-abliterated-GGUF` Q4_K_M (ungated; same files at `AI-SecurityAgent`, gated copy at `Figgledbottom`) | 445 GB | Card says a fork (vcruz305, PR #28696, before mainline support); may not load on our build | Q8_0: refusals 97 to 4 out of 100. At Q4_K_M about 29% of the attention edit is lost, so it refuses more. Has a rank-2 LoRA for other files. |
| `pqhaz/DeepSeek-V4.1-Flash-1017-heretic-GGUF` Q6_K | 457 GB | Fork (vcruz305 `runtime/deepseek41`) + its own chat template | Not 4-bit but about the same size (experts stay MXFP4). Q6_K vs Q8_0 KLD 0.0149. |
| Nearest below 4-bit: `AtomicChat` Q2_K (3.58 bits) 335 GB, mainline, KLD 0.10, MMLU unchanged; `orcarouter` Mix-256G (3.36 bits on experts) 346 GB, KLD 0.05, needs unmerged PR #30817 | 335 to 346 GB | see left | 200 to 236 GB without the lookup table, still three to four times our memory. |
| Skip: `Adolphsson/DeepSeek-V4.1-Flash-UNCENSORED-GGUF` Q4_K_M 426 GB | | | Built from the older V4.1 Flash, not 1017. |

## Warnings

- These are community edits, not releases by the model makers.
- One card (kelsey1337) warns that uncensored models follow instructions hidden in files or web pages more easily.
  OpenCode on the Mac runs with no permission prompts, so an uncensored model there can act on such text.
- Check the uploader's checksums after each download. For Flash-Next, check the date (sparse-attention bug before
  2026-09-17 in one repo).

Sources: the Hugging Face pages of each repo named above (model cards and file lists), read 2026-11-28.
