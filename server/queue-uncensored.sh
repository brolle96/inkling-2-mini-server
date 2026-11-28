#!/bin/bash
# Waits until fetch-q4.sh (Qwen3.8-Flash-Next 4-bit + 8-bit lookup table) has finished, then fetches two
# uncensored models one after the other (chosen 2026-11-28, see docs/uncensored-models.md in the project):
#   1. Inkling 2 Mini Heretic UD-Q4_K_M, 16.6 GB, from JoaoZaokk/Inkling-2-Mini-Heretic-GGUF
#   2. Qwen3.8-Flash-Next Uncensored IQ4_XS, 85.3 GB in 3 parts, from AtomicChat/Qwen3.8-Flash-Next-Uncensored-GGUF
# Pinned to the repo versions of 2026-11-28 so the checksums match. Safe to re-run: it resumes and skips
# finished files. Runs at low disk and processor priority so tests running at the same time are not disturbed.
# Log: /ai/models/queue-uncensored.log
M=/ai/models
INK_URL=https://huggingface.co/JoaoZaokk/Inkling-2-Mini-Heretic-GGUF/resolve/1f407a1edd9dbdffdfa38d331156a00cfecea2ae
QW_URL=https://huggingface.co/AtomicChat/Qwen3.8-Flash-Next-Uncensored-GGUF/resolve/2a6816c498bad48856126911fb558761ad22259b
QW=$M/Qwen3.8-Flash-Next-Uncensored-IQ4_XS
LOW="ionice -c3 nice -n 19"

log() { echo "$(date '+%d %b %H:%M') $*"; }

get() { # url, file name, local folder, sha256
  cd "$3" || exit 1
  if [ -f "$2" ]; then log "have $2"; return; fi
  log "start $2"
  until $LOW curl -L --fail -s -S -C - --retry 30 --retry-delay 10 -o "$2.part" "$1/$2"; do
    log "retry $2"; sleep 30
  done
  log "checking $2"
  # Read with O_DIRECT so the check does not push other models out of the page cache.
  sum=$($LOW dd if="$2.part" iflag=direct bs=16M status=none | sha256sum | cut -d' ' -f1)
  if [ "$sum" = "$4" ]; then
    mv "$2.part" "$2"; log "done $2 (checksum OK)"
  else
    mv "$2.part" "$2.bad"; log "FAILED $2: checksum $sum, expected $4"
  fi
}

if pgrep -f fetch-q4.sh > /dev/null; then
  log "waiting for fetch-q4.sh to finish"
  while pgrep -f fetch-q4.sh > /dev/null; do sleep 60; done
  log "fetch-q4.sh finished: $(tail -1 $M/Qwen3.8-Flash-Next-UD-Q4_K_XL/download.log)"
fi

get "$INK_URL" Inkling-2-Mini-Heretic-UD-Q4_K_M.gguf "$M" \
  71a9bda6f7fe63a90fe623a4206ffc523909a76a4450cc406d73c1b34dd7bf79

mkdir -p "$QW"
get "$QW_URL" Qwen3.8-Flash-Next-Uncensored-AD-3.86bpw-IQ4_XS-00001-of-00003.gguf "$QW" \
  51f871b038bb1ea6f5123b01b2049827e41f08303018178970325da7143dc69d
get "$QW_URL" Qwen3.8-Flash-Next-Uncensored-AD-3.86bpw-IQ4_XS-00002-of-00003.gguf "$QW" \
  a61a13c9bce5dac3e496756f0c10b9b138e758402e17030ac463bc2d180ef601
get "$QW_URL" Qwen3.8-Flash-Next-Uncensored-AD-3.86bpw-IQ4_XS-00003-of-00003.gguf "$QW" \
  9e54ff562ca5165fe202a07d4350579b027fbecec492f2094d4db1bc1fe0f718

log "ALLDONE"
