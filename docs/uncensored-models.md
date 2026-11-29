# Uncensored versions of the models we care about

Researched 2026-11-28. All quality numbers are the uploaders' own claims.

**Tested since:** the uncensored Inkling runs since 2026-11-29 17:00 (`/ai/models/inkling-196k start uncensored`,
64 tok/s at 196K, same as the normal model). The download had to be rewritten into llama.cpp's layout first
(`server/inkling2-to-loop-layout.py`, no weight changed); see `bench/results.md`, section of 29 Nov 16:45. The
uncensored DeepSeek Coder build and the full Q2_K run on TokenWing (`GUIDE.md` 6.0b).

**Download queued 2026-11-28 21:30** (the user chose the Inkling and Flash-Next picks below):
`/ai/models/queue-uncensored.sh` (copy in `server/queue-uncensored.sh`) waits for `fetch-q4.sh` to finish, then
fetches `/ai/models/Inkling-2-Mini-Heretic-UD-Q4_K_M.gguf` and the three parts in
`/ai/models/Qwen3.8-Flash-Next-Uncensored-IQ4_XS/`, each checked against the SHA-256 that Hugging Face lists.
Progress: `tail /ai/models/queue-uncensored.log`. Re-running the script resumes where it stopped.

Log of the downloads: `Inkling-2-Mini-Heretic-UD-Q4_K_M.gguf` done 28 Nov 22:26, checksum OK. The server was shut
down cleanly at 23:30 and came back at 23:46, which stopped all queue scripts (they are plain background jobs and do
not start again by themselves). Restarted 29 Nov 03:07 in order (uncensored, then DeepSeek Coder, then DeepSeek Q2_K);
the Flash-Next part resumed from 41.6 GB. Since then every download is restarted, resuming, when it is slower than
100 KB/s for 2 minutes (`--speed-limit 100000 --speed-time 120`). **Since 29 Nov 08:38 they also start again by
themselves after a server restart:** `model-downloads.service` (copy in `server/model-downloads.service`, user's OK)
runs `/ai/models/downloads-at-boot.sh` (copy in `server/downloads-at-boot.sh`), which runs every queue whose log has no
ALLDONE line yet, in order, and does nothing if a queue is already running. The Q2_K download was moved under the
service at 08:38 (it resumed from 21.3 GB); `systemctl stop model-downloads` stops it, `systemctl start
model-downloads` resumes it, `journalctl -u model-downloads` shows what the service did.
`Qwen3.8-Flash-Next-Uncensored-IQ4_XS/` (3 parts, 85.3 GB) done 29 Nov 04:06, all checksums OK.
`DeepSeek-V4.1-Flash-1017-Uncensored-Coder-IQ2_XXS/` (5 parts + Engram lookup table, 182.7 GB) done 29 Nov 08:08, all
6 checksums OK, Engram linked as part 6. The DeepSeek Q2_K download started 08:09 (about 12.5 MB/s) and was done
29 Nov 15:32: `DeepSeek-V4.1-Flash-1017-Uncensored-Q2_K/` (8 parts, 335.0 GB), all 8 checksums OK. Not tested yet.
At 15:32 the boot service had nothing left on its own list and stopped by itself; the fourth queue below then started.
**Queued 29 Nov 09:37:** `/ai/models/queue-flashnext-abliterated.sh` (copy in `server/queue-flashnext-abliterated.sh`,
log `queue-flashnext-abliterated.log`) waits for the Q2_K queue, then fetches parts 1 to 3 of mrfakename's uncensored
4-bit Flash-Next (82.5 GB, pinned to repo version `edbc213`) into `/ai/models/Qwen3.8-Flash-Next-Abliterated-UD-Q4_K_XL/`
as `Qwen3.8-Flash-Next-Abliterated-UD-Q4_K_XL-0000N-of-00004.gguf`, and makes part 4 a hard link to the 3-bit file's
part 4 after checking it (same SHA-256 `5de8b5db...`). Started 15:32, **done 29 Nov 17:22**: parts 1 to 3 checksums
OK, the 3-bit file's part 4 checked again (OK) and hard-linked as part 4 (same inode, no extra disk space). Not tested yet.

**All downloads finished 29 Nov 17:22 with every checksum OK.** At the user's order the download scripts were then
removed from the server: `queue-uncensored.sh`, `queue-deepseek-coder.sh`, `queue-deepseek-q2k.sh`,
`queue-flashnext-abliterated.sh`, `downloads-at-boot.sh` and the old `Qwen3.8-Flash-Next-UD-IQ3_XXS/fetch-parts.sh`;
`model-downloads.service` was disabled and deleted (`systemctl daemon-reload`). Before that, the copies in the
project's `server/` folder were checked to be byte-identical (SHA-256). The logs `/ai/models/queue-*.log` are kept.

**Uncensored Qwen3.8-27B, started 29 Nov 17:46 (the user's choice, after a check of newer models found nothing else
at or above the Inkling line that fits).** `/ai/models/queue-qwen27b-heretic.sh` (copy in
`server/queue-qwen27b-heretic.sh`, log `queue-qwen27b-heretic.log`) fetches `RVN-Q4_K_M-multilingual.gguf` from
`0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF` (pinned to repo version `ab8d7bd`, 16.55 GB, SHA-256
`9ed40ccc...`) as `/ai/models/Qwen3.8-27B-Heretic-RVN-Q4_K_M-multilingual.gguf`. **Done 29 Nov 18:08, checksum OK**;
the script was then removed from the server (copy in `server/`, log kept). Not tested yet.
Which file and why: the repo's card now calls its old single file `Qwen3.8-27B-Heretic-Q4_K_M.gguf` "legacy" (an
older abliteration) and recommends the RVN files: Heretic's ARA method applied three times (trohrbaugh's `-ara`, then
two more passes), KL 0.0085 against the base model, refusals 0 to 1 of 100 (publisher's numbers), official Qwen3.8 chat
template embedded, tool calls checked by the publisher through `llama-server`. The `-multilingual` family uses an
importance matrix that also covers code and tool use. Not taken: the `-mtp` twin (same weights plus Qwen's draft head,
0.45 GB more; useful only with `--spec-type draft-mtp`), the vision files.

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
memory. Download about 10 to 12 hours each. Disk after the queued downloads: about 900 GB free, room for one.

**Speed correction (same evening).** I first wrote "under 1 tok/s" for these, assuming every expert is used about
equally. That is wrong for this model. tandem.cpp's `docs/results.md` shows strong reuse: 98.7% cache hits with 87 GiB
of experts cached. On a PC with our processor (i5-14600KF), a 16 GB card and 64 GB of memory, the IQ2_XS file
(139 GiB of experts) ran at 7.4 tok/s with plain llama.cpp, 14.2 with tandem.cpp and 10.4 with Strata. Maya-S (178 GB)
on a 16 GB card + 64 GB: tandem 9.4, Maya 6.0. My new guesses for our 67 GB (not measured): AtomicChat Q2_K
(200 GB without the lookup table) 3 to 6 tok/s in plain llama.cpp; pqhaz Q6_K (about 296 GB) slower, 2 to 4.

**TokenWing cannot run any DeepSeek V4.1 file today.** Our copy (v0.2.0, 21 Nov, no newer release) knows `deepseek4`
but not `deepseek41`, the type of every V4.1 Flash 1017 file. Mainline added `deepseek41` in PR #31086
(25 Oct, 950-line model file, 39 files). The user said not to work on a port (2026-11-28). Plain llama.cpp has its own
expert cache (`--moe-cache-mib`) and on-demand lookup table.

**pqhaz Q6_K, more facts.** Heretic edit of the 38 attention output tensors (blocks 2 to 39), strength 2.5; experts,
lookup tables and vision untouched. Refusals 97 to 1 of 100 (JBB, chat), 92 to 1 with thinking; KL 0.136 on harmless
prompts; no MMLU or coding tests; replies with thinking got longer (median 357 to 1,517 tokens). The GGUF card says
the files **do not load in upstream llama.cpp**: made with the vcruz305 fork before #31086, and the lookup-table format
and metadata keys differ (upstream: BF16 table, hash constants in `ple_*`). Converting it again needs the full-size
weights. Lookup tables are probably parts 2 and 6 (80.6 GB each).

**AtomicChat Q2_K, more facts.** One refusal direction (block 25, strength 2.0) removed from every residual-writing
weight before quantizing; same tensor types and importance matrix as Unsloth's UD-Q2_K_XL. Part 3 (135 GB) is the
lookup table. Checked by AtomicChat on mainline master: loads unchanged, same predictions. Run: `--jinja -c 32768`,
keep memory mapping on; thinking on by default.

**AtomicChat Q2_K queued 2026-11-28 21:53** (the user's choice): `/ai/models/queue-deepseek-q2k.sh` (copy in
`server/queue-deepseek-q2k.sh`, log `queue-deepseek-q2k.log`) waits for the three other download scripts, then fetches
the 8 parts into `/ai/models/DeepSeek-V4.1-Flash-1017-Uncensored-Q2_K/`, pinned to repo version `f64db73` and checked
by SHA-256. Started 29 Nov 08:09, expected done around 15:40. Free disk afterwards about 880 GB.

| Option | Size | Engine | Notes |
|---|---|---|---|
| `unsloth/DeepSeek-V4.1-Flash-1017-GGUF` UD-Q4_K_XL + `AtomicChat` LoRA (`lora/DeepSeek-V4.1-Flash-1017-Uncensored-LoRA.gguf`, 0.5 GB) | 501 GB | Mainline (Unsloth's files, AtomicChat tested on master) | Run with `--lora-scaled <file> 2.0`. LoRA measured only on UD-Q2_K_XL (refusals 0%, MMLU +0.55, 20/20 tool calls); card says it works on any file of about 2 bits or more. Keeps a clean base model too. |
| `mrfakename/DeepSeek-V4.1-Flash-1017-abliterated-GGUF` Q4_K_M (ungated; same files at `AI-SecurityAgent`, gated copy at `Figgledbottom`) | 445 GB | Card says a fork (vcruz305, PR #28696, before mainline support); may not load on our build | Q8_0: refusals 97 to 4 out of 100. At Q4_K_M about 29% of the attention edit is lost, so it refuses more. Has a rank-2 LoRA for other files. |
| `pqhaz/DeepSeek-V4.1-Flash-1017-heretic-GGUF` Q6_K | 457 GB | Fork (vcruz305 `runtime/deepseek41`) + its own chat template | Not 4-bit but about the same size (experts stay MXFP4). Q6_K vs Q8_0 KLD 0.0149. |
| Nearest below 4-bit: `AtomicChat` Q2_K (3.58 bits) 335 GB, mainline, KLD 0.10, MMLU unchanged; `orcarouter` Mix-256G (3.36 bits on experts) 346 GB, KLD 0.05, needs unmerged PR #30817 | 335 to 346 GB | see left | 200 to 236 GB without the lookup table, still three to four times our memory. |
| Skip: `Adolphsson/DeepSeek-V4.1-Flash-UNCENSORED-GGUF` Q4_K_M 426 GB | | | Built from the older V4.1 Flash, not 1017. |

## Smarter uncensored Qwen3.8-Flash-Next (researched 2026-11-29)

The question: is there an uncensored Flash-Next that is smarter than the AtomicChat IQ4_XS we downloaded? Yes. The
AtomicChat file is called IQ4_XS, but its expert weights (the part that does most of the work) are mostly 2 to 3 bits.
I read the headers of both files on the server:

| File | Experts | Lookup table (on disk) | Rest | Total |
|---|---|---|---|---|
| Normal Unsloth UD-IQ3_XXS (3-bit) | 50.3 GB: IQ4_NL 21.2, IQ2_S 14.0, IQ3_XXS 13.5, IQ4_XS 0.9 | IQ4_NL 28.8 | 4.5 | 83.6 GB |
| AtomicChat uncensored "IQ4_XS" (downloaded) | 47.8 GB: IQ4_NL 22.6, IQ2_XS 17.5, IQ3_XXS 7.7 | Q4_1 32.0 | 5.5 | 85.3 GB |
| Normal Unsloth UD-Q4_K_XL (4-bit, deleted from the server 29 Nov) | 77.0 GB: Q4_K 44.4 + Q5_K 1.2 (gate/up), Q5_1 27.1 + Q8_0 4.5 (down) | IQ4_NL 28.8 | about 5 | 111.3 GB |
| AtomicChat uncensored "Q5_K_M" | 69.8 GB: IQ4_XS 32.1, IQ4_NL 17.0, Q5_K 13.8, Q5_0 6.9 | Q4_1 32.0 | | 107.3 GB |

(Experts and lookup table of the last two rows are from the research agent's header reads, not mine.)

**Best pick, queued 2026-11-29 09:37 (the user's choice): `mrfakename/Qwen3.8-Flash-Next-abliterated-GGUF`, folder `UD-Q4_K_XL`** (4 parts, 111.3 GB, not gated,
made 2026-11-18). It is Unsloth's UD-Q4_K_XL with the uncensoring edit applied in place: one refusal direction at
strength 1.6 projected out of `attn_output` (12 full-attention layers), `ssm_out` (36 linear-attention layers) and
`ffn_down_shexp` (all 48); only those 96 tensors were dequantized, edited and requantized to their original types. The
routed experts and the lookup table are not touched. Checked by me on the Hugging Face file list: parts 1 and 4 have the
same SHA-256 as Unsloth's (`acc44040...`, `5de8b5db...`), and part 4 is also identical to our 3-bit folder's part 4
(the lookup table, still on the server). So only parts 2 and 3 (49.7 + 32.8 = 82.5 GB, about 2 hours) need
downloading; part 4 can be a hard link. Uploader's numbers: refusals 99 to 7 of 100 (chat) and 96 to 1 of 100 (think
mode), first-token KL on harmless prompts 0.068; tested on mainline llama.cpp commit `2cbfc3c`. Same layout as the
4-bit file we ran in TokenWing (17 to 20 tok/s with real prompts), so the same preparation and about the same speed
are expected. Not tested by us. The repo also has the edit as a 2.3 MB LoRA (`abliteration-lora.gguf`, for use on the
normal Unsloth file with `--lora`) and a Q8_0 draft head.

Second: **the huihui v2 edit**, the only one with a coding number. It edits the same three tensor kinds, experts not
touched. Third-party test (nazeshinjite, at Q5): Aider Polyglot pass@2 92.9% against 90.5% for the normal model
(that is, no loss), refusals 14 of 100 (harmful_behaviors), 3 of 100 on JailbreakBench with thinking, KLD 0.040.
Ready-made on Unsloth's file: `lhh5051/Qwen3.8-Flash-Next-UD-Q4_K_XL-Huihui-Abliterated`, three strengths
(`ablate-0/1/2`), 111.3 GB each; part 4 again identical to ours, parts 1 to 3 differ. As a LoRA:
`nazeshinjite/Qwen3.8-Flash-Next-Abliterated-LoRA` (2.3 MB). `huihui-ai`'s own `unsloth-UD-Q4_K_XL-V2` is
re-quantized with its own importance matrix and split differently (no shared parts).

Others, from the research agent (not checked by me):
- `NeosQ/Qwen3.8-Flash-Next-Uncensored-UD-Q4_K_XL` (111.3 GB): orcarouter's uncensored weights quantized to
  Unsloth's layout with Unsloth's importance matrix. Orcarouter edits the experts too. AtomicChat measured orcarouter
  at Q8_0: KLD 0.022, MMLU 86.65%.
- `spiritfather/Qwen3.8-Flash-Next-heretic-2-GGUF` Q4_K_M (140.4 GB, lookup table Q8_0): Heretic, closest to the
  original in AtomicChat's test (KLD 0.019, MMLU 87.2%), but bigger.
- Make our own: uncensored full weights are about 360 GB (`trohrbaugh/Qwen3.8-Flash-Next-heretic-2` not gated);
  Unsloth's importance matrix is published (`imatrix_unsloth.gguf_file`, 0.58 GB); mainline converts `qwen4exp`.
  Worth it only for heretic-2 (it edits the experts and has the lowest KLD). About 8.5 h download.
- Bigger: Unsloth UD-Q5_K_XL (158.3 GB, experts 98.4 GB) plus one of the LoRAs. More streaming than the 4-bit file,
  so probably slower than 17 to 20 tok/s. Not measured.

## Warnings

- These are community edits, not releases by the model makers.
- One card (kelsey1337) warns that uncensored models follow instructions hidden in files or web pages more easily.
  OpenCode on the Mac runs with no permission prompts, so an uncensored model there can act on such text.
- Check the uploader's checksums after each download. For Flash-Next, check the date (sparse-attention bug before
  2026-09-17 in one repo).

Sources: the Hugging Face pages of each repo named above (model cards and file lists), read 2026-11-28.
