#!/bin/bash
# Makes the TokenWing version of the uncensored 4-bit Qwen3.8-Flash-Next (mrfakename "Abliterated UD-Q4_K_XL", 4 parts)
# as TWO files in its own folder: file 1 holds everything except the lookup table (repacked for TokenWing), file 2 is
# the lookup table alone. Then it adds a second pair of names ("ple8") whose file 2 is the 8-bit lookup table
# (/ai/models/Qwen3.8-Flash-Next-engram): this file's own table is Unsloth's unchanged 4-bit one (its part 4 has the
# same checksum as the 3-bit file's part 4), so Unsloth's 8-bit table fits it. The downloaded parts are only read.
# Needs about 230 GB free while it runs.
set -u
SRC=/ai/models/Qwen3.8-Flash-Next-Abliterated-UD-Q4_K_XL
OUT=/ai/models/Qwen3.8-Flash-Next-Abliterated-UD-Q4_K_XL-tokenwing
N=Qwen3.8-Flash-Next-Abliterated-UD-Q4_K_XL
T=/ai/tokenwing
PLE8=/ai/models/Qwen3.8-Flash-Next-engram/Qwen3.8-Flash-Next-engram-Q8_0.part2of2.gguf
mkdir -p $OUT && cd $OUT || exit 1
echo "$(date +%H:%M) merge the four parts"
$T/build-hip/bin/llama-gguf-split --merge $SRC/$N-00001-of-00004.gguf $OUT/$N-merged.gguf 2>&1 | tail -1
[ -s $OUT/$N-merged.gguf ] || { echo "merge FAILED"; exit 1; }
echo "$(date +%H:%M) split again: all tensors but the lookup table in file 1, the table alone in file 2"
$T/build-hip/bin/llama-gguf-split --split --split-max-tensors 1223 $OUT/$N-merged.gguf $OUT/$N-2part 2>&1 | tail -3
ls $OUT/$N-2part-0000*-of-0000*.gguf | sed 's|.*/||'
[ -s $OUT/$N-2part-00002-of-00002.gguf ] || { echo "split did not give exactly two files: FAILED"; ls -la $OUT; exit 1; }
rm -f $OUT/$N-merged.gguf
echo "$(date +%H:%M) repack file 1 for TokenWing"
python3 $T/tokenwing-tools/experts/make_model_file.py $OUT/$N-2part-00001-of-00002.gguf -o $OUT/$N.tokenwing-00001-of-00002.gguf 2>&1 | tail -8
if [ -s $OUT/$N.tokenwing-00001-of-00002.gguf ]; then
  rm -f $OUT/$N-2part-00001-of-00002.gguf
  mv $OUT/$N-2part-00002-of-00002.gguf $OUT/$N.tokenwing-00002-of-00002.gguf
  # the same file 1 under a second name, with the 8-bit lookup table as its file 2
  ln -f $OUT/$N.tokenwing-00001-of-00002.gguf $OUT/$N-ple8.tokenwing-00001-of-00002.gguf
  ln -sfn $PLE8 $OUT/$N-ple8.tokenwing-00002-of-00002.gguf
else
  echo "repack FAILED"
fi
ls -la $OUT | awk '{print $5, $9, $10, $11}'
df -h /ai | tail -1
echo "$(date +%H:%M) ALLDONE"
