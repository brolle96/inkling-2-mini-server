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
- **The lookup table is read row by row.** It is created with `TENSOR_READ_LAZY`: memory-mapped even when the load
  mode is not `mmap`, never locked in memory, and the rows a prompt needs are fetched ahead. A split file that holds
  only this tensor is a known special case in the loader. So it will not be loaded whole.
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

### 1.4 State of the server (2026-11-28 18:20)

- The optimized Inkling server is running on the daily port and uses both cards. A Qwen test needs it stopped
  first. That is the owner's decision.
- Full-performance mode is on. The four model files are in place. 1.6 TB of disk is free.

## 2. Web research

Not written yet: six research agents are running (quality of the 3-bit file, a coding test, llama.cpp support,
expert placement and speed, chat template and tools, other engines).

## 3. Plan for the first test

Not written yet. It follows from sections 1 and 2.
