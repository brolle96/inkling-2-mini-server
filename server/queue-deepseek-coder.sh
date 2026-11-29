#!/bin/bash
# Waits until fetch-q4.sh and queue-uncensored.sh have finished, then fetches the uncensored DeepSeek V4.1 Flash 1017
# Coder build (chosen 2026-11-28, see docs/uncensored-models.md in the project):
#   Abiray/DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-Coder-GGUF: 5 model parts (72.1 GB) + Engram lookup table (110.6 GB)
# Pinned to the repo version of 2026-11-28 so the checksums match. Safe to re-run: it resumes and skips finished
# files. A download slower than 100 KB/s for 2 minutes is restarted (resumes). Runs at low disk and processor priority. Log: /ai/models/queue-deepseek-coder.log
M=/ai/models
URL=https://huggingface.co/Abiray/DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-Coder-GGUF/resolve/cfe5da6df1b4e22baf864e33f5132a6202c821e3
D=$M/DeepSeek-V4.1-Flash-1017-Uncensored-Coder-IQ2_XXS
P=DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-Coder-IQ2_XXS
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

for s in fetch-q4.sh queue-uncensored.sh; do
  if pgrep -f "$s" > /dev/null; then
    log "waiting for $s to finish"
    while pgrep -f "$s" > /dev/null; do sleep 60; done
    log "$s finished"
  fi
done

mkdir -p "$D"
get "$URL" $P-00001-of-00006.gguf "$D" 108e63d27240da2d99846250727a7b282e05a7fdf2448435e81904b9a98d8a4a
get "$URL" $P-00002-of-00006.gguf "$D" a503855d07b92bb9cf87583791788019cc5dcf57e46c9f80b99ae597b69fc880
get "$URL" $P-00003-of-00006.gguf "$D" a402c6d3ff9ebe5213cef3e59c6e7bb95f00f749d07f5491276acc35d01bf0db
get "$URL" $P-00004-of-00006.gguf "$D" ca5e46dada8e6dd915532ddb0b5dd779d7cc59402ef8cb08fc0030671c559f43
get "$URL" $P-00005-of-00006.gguf "$D" f375be5b2b08d0f4cacbc09462b97f98e674c5a91e7104815d3b4b9139204f74
get "$URL" DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf "$D" 3dac4c54893ad7aa89103c0028500eadc78e74112cef3a2930a97e67dc9fb4f3

# The model card says the lookup table must be found as part 6 of the split set.
if [ -f "$D/DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf" ] && [ ! -e "$D/$P-00006-of-00006.gguf" ]; then
  ln -s DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf "$D/$P-00006-of-00006.gguf" && log "linked Engram as part 6"
fi

log "ALLDONE"
