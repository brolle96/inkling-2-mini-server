#!/bin/bash
# Fetches the parts of Qwen3.8-Flash-Next UD-IQ3_XXS (83.6 GB) from Hugging Face, two at a time. Safe to re-run: it resumes.
cd /ai/models/Qwen3.8-Flash-Next-UD-IQ3_XXS
BASE=https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/main/UD-IQ3_XXS
get() {
  f=Qwen3.8-Flash-Next-UD-IQ3_XXS-0000$1-of-00004.gguf
  [ -f "$f" ] && return
  curl -L --fail -s -S -C - --retry 30 --retry-delay 10 -o "$f.part" "$BASE/$f" && mv "$f.part" "$f" || echo "FAILED $f"
}
get 1; get 3
get 4 & get 2 & wait
echo ALLDONE
