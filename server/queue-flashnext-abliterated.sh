#!/bin/bash
# Waits until the other download queues have finished, then fetches the uncensored ("abliterated") 4-bit
# Qwen3.8-Flash-Next (chosen 2026-11-29, see docs/uncensored-models.md in the project):
#   mrfakename/Qwen3.8-Flash-Next-abliterated-GGUF, folder UD-Q4_K_XL: Unsloth's UD-Q4_K_XL with one refusal direction
#   removed from 96 small tensors (experts and lookup table untouched). 4 parts, 111.3 GB.
# Part 4 (the 28.8 GB lookup table) has the same SHA-256 as part 4 of our 3-bit Unsloth file, so it is not downloaded:
# it becomes a hard link to that file (no extra disk space) and is checked again. Parts 1 to 3 (82.5 GB) are fetched.
# Files are renamed to Qwen3.8-Flash-Next-Abliterated-UD-Q4_K_XL-0000N-of-00004.gguf so they cannot be mixed up with
# the normal file; llama.cpp finds split parts by that name pattern.
# Pinned to the repo version of 2026-11-29 so the checksums match. Safe to re-run: it resumes and skips finished
# files. Runs at low disk and processor priority. Log: /ai/models/queue-flashnext-abliterated.log
M=/ai/models
URL=https://huggingface.co/mrfakename/Qwen3.8-Flash-Next-abliterated-GGUF/resolve/edbc213bf70c256e510ffe125cfe7e54c4e129b9/UD-Q4_K_XL
R=Qwen3.8-Flash-Next-UD-Q4_K_XL
N=Qwen3.8-Flash-Next-Abliterated-UD-Q4_K_XL
D=$M/$N
T3=$M/Qwen3.8-Flash-Next-UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00004-of-00004.gguf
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

for s in queue-uncensored.sh queue-deepseek-coder.sh queue-deepseek-q2k.sh; do
  if pgrep -f "$s" > /dev/null; then
    log "waiting for $s to finish"
    while pgrep -f "$s" > /dev/null; do sleep 60; done
    log "$s finished"
  fi
done

mkdir -p "$D"
get "$URL" $R-00001-of-00004.gguf "$D" acc44040f74d0e55fb89c3967056cce5dbda1bcc52e909c3ba6fc72b5e9c0858 $N-00001-of-00004.gguf
get "$URL" $R-00002-of-00004.gguf "$D" 2fe306e850d25cc8aab801988206dc92d35103cc0aba2d8f95e1f8a23a5569ea $N-00002-of-00004.gguf
get "$URL" $R-00003-of-00004.gguf "$D" 49fe5e502368f86d37603b64e69a625ee59a1241398a0ae0391ead2f98bbda78 $N-00003-of-00004.gguf

P4=$D/$N-00004-of-00004.gguf
SUM4=5de8b5dbf89409acc39468decafd4a4a95b13c29d88a14b0356107897829ec36
if [ -f "$P4" ]; then
  log "have $N-00004-of-00004.gguf"
elif [ -f "$T3" ]; then
  log "checking the 3-bit file's lookup table before linking it as part 4"
  sum=$(check "$T3")
  if [ "$sum" = "$SUM4" ]; then
    ln "$T3" "$P4" && log "done $N-00004-of-00004.gguf (hard link to the 3-bit file's part 4, checksum OK)"
  else
    log "FAILED part 4: the 3-bit file's part 4 has checksum $sum, expected $SUM4"
  fi
else
  log "3-bit file's part 4 is missing, downloading part 4 instead"
  get "$URL" $R-00004-of-00004.gguf "$D" $SUM4 $N-00004-of-00004.gguf
fi

log "ALLDONE"
