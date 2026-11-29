#!/bin/bash
# Makes the TokenWing version of the DeepSeek V4.1 Flash 1017 uncensored Coder file as TWO files in its own folder:
# file 1 = everything except the lookup table, repacked for TokenWing; file 2 = the lookup table (a copy of the
# downloaded table file that shares its data blocks, with the two "file 2 of 2" numbers set in its header).
# The downloaded parts are only read. Needs about 150 GB free while it runs, about 75 GB at the end.
set -u
SRC=/ai/models/DeepSeek-V4.1-Flash-1017-Uncensored-Coder-IQ2_XXS
OUT=/ai/models/DeepSeek-V4.1-Flash-1017-Uncensored-Coder-IQ2_XXS-tokenwing
N=DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-Coder-IQ2_XXS
T=/ai/tokenwing
mkdir -p $OUT && cd $OUT || exit 1
echo "$(date +%H:%M) join parts 1 to 5 (without the lookup table)"
python3 -I /ai/models/gguf_join_parts.py $OUT/$N-2part-00001-of-00002.gguf $SRC/$N-0000{1,2,3,4,5}-of-00006.gguf 2>&1 | tail -8 || exit 1
[ -s $OUT/$N-2part-00001-of-00002.gguf ] || { echo "join failed"; exit 1; }
echo "$(date +%H:%M) file 2: a block-sharing copy of the lookup table, numbered 2 of 2"
cp --reflink=auto $SRC/DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf $OUT/$N-2part-00002-of-00002.gguf
python3 -I - $OUT/$N-2part-00002-of-00002.gguf <<'PY'
import struct, sys
path = sys.argv[1]
with open(path, "r+b") as f:
    head = f.read(1 << 20)
    for key, val in ((b"split.no", 1), (b"split.count", 2)):
        pat = struct.pack("<Q", len(key)) + key + struct.pack("<I", 2)   # key, then value type 2 = 16-bit number
        if head.count(pat) != 1:
            sys.exit("key %r not found exactly once" % key)
        pos = head.index(pat) + len(pat)
        old = struct.unpack("<H", head[pos:pos + 2])[0]
        f.seek(pos); f.write(struct.pack("<H", val))
        print("  %s: %d -> %d" % (key.decode(), old, val))
PY
echo "$(date +%H:%M) repack file 1 for TokenWing"
python3 $T/tokenwing-tools/experts/make_model_file.py $OUT/$N-2part-00001-of-00002.gguf -o $OUT/$N.tokenwing-00001-of-00002.gguf 2>&1 | tail -10
if [ -s $OUT/$N.tokenwing-00001-of-00002.gguf ]; then
  rm -f $OUT/$N-2part-00001-of-00002.gguf
fi
ls -la $OUT | awk '{print $5, $9, $10, $11}'
df -h /ai | tail -1
echo "$(date +%H:%M) ALLDONE"
