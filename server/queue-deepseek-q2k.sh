#!/bin/bash
# Waits until fetch-q4.sh, queue-uncensored.sh and queue-deepseek-coder.sh have finished, then fetches the uncensored
# DeepSeek V4.1 Flash 1017 Q2_K build (chosen 2026-11-28, see docs/uncensored-models.md in the project):
#   AtomicChat/DeepSeek-V4.1-Flash-1017-Uncensored-GGUF, folder 3.58bpw-Q2_K: 8 parts, 334.8 GB
#   (part 3, 135 GB, is the lookup table). Runs on mainline llama.cpp as it is; no links needed.
# Pinned to the repo version of 2026-11-28 so the checksums match. Safe to re-run: it resumes and skips finished
# files. A download slower than 100 KB/s for 2 minutes is restarted (resumes). Runs at low disk and processor priority. Log: /ai/models/queue-deepseek-q2k.log
M=/ai/models
F=DeepSeek-V4.1-Flash-1017-Uncensored-3.58bpw-Q2_K
URL=https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1017-Uncensored-GGUF/resolve/f64db7329d89507e6ea17fb2111841242209a863/$F
D=$M/DeepSeek-V4.1-Flash-1017-Uncensored-Q2_K
LOW="ionice -c3 nice -n 19"

log() { echo "$(date '+%d %b %H:%M') $*"; }

get() { # url, file name, local folder, sha256
  cd "$3" || exit 1
  if [ -f "$2" ]; then log "have $2"; return; fi
  log "start $2"
  until $LOW curl -L --fail -s -S -C - --retry 30 --retry-delay 10 --speed-limit 100000 --speed-time 120 -o "$2.part" "$1/$2"; do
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

for s in fetch-q4.sh queue-uncensored.sh queue-deepseek-coder.sh; do
  if pgrep -f "$s" > /dev/null; then
    log "waiting for $s to finish"
    while pgrep -f "$s" > /dev/null; do sleep 60; done
    log "$s finished"
  fi
done

mkdir -p "$D"
get "$URL" $F-00001-of-00008.gguf "$D" c0c43a0337b54e93d17d794eb86c5128205ceba27c4da220eba78609627599a9
get "$URL" $F-00002-of-00008.gguf "$D" fadce4212681d5813fbea9f50f2f2741cababa59a261868e24800b86064c4cdf
get "$URL" $F-00003-of-00008.gguf "$D" 787f3287b413a34ec40f5614ca7537a5e6a58e08a49e0d00183411bf18272983
get "$URL" $F-00004-of-00008.gguf "$D" 0b048b0a86a95ad422c322eddd4b6534783a621d68aa6aaca8c7e269d9427dbc
get "$URL" $F-00005-of-00008.gguf "$D" 2eecfd486ee85f4d1323fa3e32d1a5eea9bed97cf052d4dcd32ad3652119898b
get "$URL" $F-00006-of-00008.gguf "$D" 9e54f30602c0ff4237f5ace21d8fc8fe1f1d2120485f2e70279faf0cbbb20394
get "$URL" $F-00007-of-00008.gguf "$D" 16a5ddb6dccc516d522b6daa9f109e2e42587ad40c7bc15716d4d52d3d1d2845
get "$URL" $F-00008-of-00008.gguf "$D" a748aec4604ac6cd66e3f2b9bd9a3ae9cc134d62b6f2ef1f1946617c2aeaca90

log "ALLDONE"
