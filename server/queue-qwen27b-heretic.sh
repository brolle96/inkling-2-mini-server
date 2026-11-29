#!/bin/bash
# Fetches the uncensored Qwen3.8-27B (chosen 2026-11-29, see docs/uncensored-models.md in the project):
#   0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF, file RVN-Q4_K_M-multilingual.gguf (16.55 GB).
# RVN = Heretic ARA abliteration refined twice; publisher: KL 0.0085 against the base model, refusals 0 to 1 of 100.
# The repo's card recommends the "-multilingual" files (code and tool use in the calibration set) over the older
# single file Qwen3.8-27B-Heretic-Q4_K_M.gguf, which it calls legacy.
# Saved as /ai/models/Qwen3.8-27B-Heretic-RVN-Q4_K_M-multilingual.gguf, next to our normal Qwen3.8-27B file.
# Pinned to the repo version of 2026-11-29 so the checksum matches. Safe to re-run: it resumes and skips a finished
# file. Runs at low disk and processor priority. Log: /ai/models/queue-qwen27b-heretic.log
M=/ai/models
URL=https://huggingface.co/0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF/resolve/ab8d7bd81d03117501e4da60cccdff4c80f0eea0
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

get "$URL" RVN-Q4_K_M-multilingual.gguf "$M" 9ed40ccc8b8432f38b9a85d0ca67928167f5719e8c10bd299e56d34facaf6e61 \
  Qwen3.8-27B-Heretic-RVN-Q4_K_M-multilingual.gguf

log "ALLDONE"
