#!/bin/bash
# Makes the TokenWing version of the full DeepSeek V4.1 Flash 1017 uncensored file (AtomicChat, "3.58bpw Q2_K", 8 parts,
# 384 experts per layer) as TWO files in its own folder:
#   file 1 = everything except the lookup table (parts 1, 2, 4 to 8 joined, then repacked for TokenWing, about 186 GiB);
#   file 2 = the lookup table: a copy of part 3 (5-bit, 126 GiB) that shares its data blocks with the download, with the
#            two "file 2 of 2" numbers set in its header.
# The downloaded parts are only read. Needs about 400 GB free while it runs, about 200 GB at the end.
#
# Another lookup table (for example Unsloth's 8-bit one, once the engine reads its format) replaces file 2 only:
#   LOOKUP=/path/to/table.gguf bash prep-deepseek41-q2k-tokenwing.sh lookup
set -u
SRC=/ai/models/DeepSeek-V4.1-Flash-1017-Uncensored-Q2_K
OUT=/ai/models/DeepSeek-V4.1-Flash-1017-Uncensored-Q2_K-tokenwing
N=DeepSeek-V4.1-Flash-1017-Uncensored-3.58bpw-Q2_K
T=/ai/tokenwing
LOOKUP=${LOOKUP:-$SRC/$N-00003-of-00008.gguf}
mkdir -p $OUT && cd $OUT || exit 1

lookup() {
    echo "$(date +%H:%M) file 2: a block-sharing copy of the lookup table $(basename "$LOOKUP"), numbered 2 of 2"
    rm -f $OUT/$N-2part-00002-of-00002.gguf
    cp --reflink=auto "$LOOKUP" $OUT/$N-2part-00002-of-00002.gguf || exit 1
    python3 -I - $OUT/$N-2part-00002-of-00002.gguf <<'PY' || exit 1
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
    ln -sfn $OUT/$N-2part-00002-of-00002.gguf $OUT/$N.tokenwing-00002-of-00002.gguf
}

if [ "${1:-}" = lookup ]; then
    lookup
    ls -la $OUT | awk '{print $5, $9, $10, $11}'
    exit 0
fi

echo "$(date +%H:%M) join parts 1, 2, 4 to 8 (everything but the lookup table, part 3)"
python3 -I /ai/models/gguf_join_parts.py $OUT/$N-2part-00001-of-00002.gguf \
    $SRC/$N-0000{1,2,4,5,6,7,8}-of-00008.gguf 2>&1 | tail -8 || exit 1
[ -s $OUT/$N-2part-00001-of-00002.gguf ] || { echo "join failed"; exit 1; }
lookup
echo "$(date +%H:%M) repack file 1 for TokenWing"
python3 $T/tokenwing-tools/experts/make_model_file.py $OUT/$N-2part-00001-of-00002.gguf -o $OUT/$N.tokenwing-00001-of-00002.gguf 2>&1 | tail -12
if [ -s $OUT/$N.tokenwing-00001-of-00002.gguf ]; then
    rm -f $OUT/$N-2part-00001-of-00002.gguf
fi
ls -la $OUT | awk '{print $5, $9, $10, $11}'
df -h /ai | tail -1
echo "$(date +%H:%M) ALLDONE"
