#!/bin/bash
# Fetches Ternary Bonsai 2.5 27B (owner's choice 2026-11-29; see GUIDE 6.8 in the project):
#   prism-ml/Ternary-Bonsai-2.5-27B-GGUF, PrismML's ternary (1.76 bits per weight) Qwen3.8-27B, Apache 2.0.
# Only the Q2_0 packing runs on our llama.cpp builds (upstream Bonsai support #29600, Vulkan Hadamard kernels
# #29772); PTQ1_0 and PQ2_0 need PrismML's fork, which has no AMD kernels, so they are not fetched.
# Files, in this order:
#   Ternary-Bonsai-2.5-27B-Q2_0.gguf        7.67 GB  the model
#   Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf    7.91 GB  the same model plus PrismML's MTP draft head (blk.64), for
#                                                   faster writing with --spec-type draft-mtp
#   Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf 0.93 GB  image input, full precision (the Q8_0 one is not fetched)
# Saved in /ai/models/Ternary-Bonsai-2.5-27B/. Pinned to the repo version of 2026-11-24 so the checksums match.
# Safe to re-run: it resumes and skips a finished file. Runs at low disk and processor priority.
# Log: /ai/models/queue-bonsai25.log
M=/ai/models/Ternary-Bonsai-2.5-27B
URL=https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/resolve/28a7093cc25bc151cc2b284c5570f12ce343fdcf
LOW="ionice -c3 nice -n 19"

log() { echo "$(date '+%d %b %H:%M') $*"; }

check() { # file: prints its SHA-256, read with O_DIRECT so other models stay in the page cache
  $LOW dd if="$1" iflag=direct bs=16M status=none | sha256sum | cut -d' ' -f1
}

get() { # url, remote file name, local folder, sha256, local file name
  cd "$3" || exit 1
  if [ -f "$5" ]; then log "have $5"; return; fi
  log "start $5"
  until $LOW curl -L --fail -s -S -C - --retry 30 --retry-delay 10 --speed-limit 100000 --speed-time 120 -o "$5.part" "$1/$2"; do
    log "retry $5"; sleep 30
  done
  log "checking $5"
  sum=$(check "$5.part")
  if [ "$sum" = "$4" ]; then
    mv "$5.part" "$5"; log "done $5 (checksum OK)"
  else
    mv "$5.part" "$5.bad"; log "FAILED $5: checksum $sum, expected $4"
  fi
}

mkdir -p "$M"
F=Ternary-Bonsai-2.5-27B
get "$URL" $F-Q2_0.gguf "$M" 84496171ca79d4d33fb45612a2afd8303ec494baf916281023b7dc9cb3b3b9fa $F-Q2_0.gguf
get "$URL" $F-Q2_0-mtp.gguf "$M" b0f83de8481c3200c529aef5fb495dbfedf2a4a3f017f7a3ea0a69c67be1d306 $F-Q2_0-mtp.gguf
get "$URL" $F-mmproj-BF16.gguf "$M" e287342d92332fa3577ed1d42e921dac9370c08da58ba9337fa450f6cc76cfd7 $F-mmproj-BF16.gguf

log "ALLDONE"
