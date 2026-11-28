"""Show which storage type every kind of tensor in a GGUF file has (reads only the file header).
Layer numbers in tensor names are folded into "N", so each kind of tensor is one line.
Used to check that a backend supports every weight type of a model before loading it.

  ssh root@SERVER 'python3 -I - FILE.gguf [FILE2.gguf ...]' < bench/tensor_types.py
  ssh root@SERVER 'python3 -I - --meta FILE.gguf' < bench/tensor_types.py      also print the settings in the header
"""
import os
import re
import struct
import sys
from collections import defaultdict

TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K",
         11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
         19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32",
         27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4", 40: "NVFP4"}
S = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
MiB = 1048576.0

args = sys.argv[1:]
show_meta = "--meta" in args
paths = [a for a in args if not a.startswith("--")]


def scan(path):
    f = open(path, "rb")

    def rd(fmt):
        return struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))[0]

    def rstr():
        n = rd("Q")
        return f.read(n).decode("utf-8", "replace")

    def val(t):
        if t in S:
            return rd(S[t])
        if t == 8:
            return rstr()
        if t == 9:
            et = rd("I")
            n = rd("Q")
            if et in S:
                f.seek(n * struct.calcsize(S[et]), 1)
            else:
                for _ in range(n):
                    val(et)
            return "[%d items]" % n

    assert f.read(4) == b"GGUF"
    rd("I")
    nt = rd("Q")
    nk = rd("Q")
    align = 32
    meta = []
    for _ in range(nk):
        k = rstr()
        t = rd("I")
        v = val(t)
        if k == "general.alignment":
            align = v
        meta.append((k, v))
    tensors = []
    for _ in range(nt):
        name = rstr()
        nd = rd("I")
        dims = [rd("Q") for _ in range(nd)]
        ty = rd("I")
        off = rd("Q")
        tensors.append((off, name, dims, ty))
    data_start = (f.tell() + align - 1) // align * align
    total = os.path.getsize(path) - data_start
    tensors.sort()
    out = []
    for i, (off, name, dims, ty) in enumerate(tensors):
        end = tensors[i + 1][0] if i + 1 < len(tensors) else total
        out.append((name, dims, ty, end - off))
    return meta, out


by_type = defaultdict(lambda: [0, 0])
kinds = defaultdict(lambda: [0, 0, set(), set()])
for p in paths:
    meta, tensors = scan(p)
    print("file: %s, %d tensors" % (os.path.basename(p), len(tensors)))
    if show_meta:
        for k, v in meta:
            s = str(v)
            if len(s) > 110:
                s = s[:110].replace("\n", " ") + " ... (%d characters)" % len(str(v))
            print("  %s = %s" % (k, s))
    for name, dims, ty, sz in tensors:
        tn = TYPES.get(ty, "type%d" % ty)
        by_type[tn][0] += 1
        by_type[tn][1] += sz
        kind = re.sub(r"^blk\.\d+\.", "blk.N.", name)
        e = kinds[(kind, tn)]
        e[0] += 1
        e[1] += sz
        e[2].add("x".join(map(str, dims)))
        m = re.match(r"blk\.(\d+)\.", name)
        if m:
            e[3].add(int(m.group(1)))

print()
print("storage types, all files together:")
for tn, (n, sz) in sorted(by_type.items(), key=lambda kv: -kv[1][1]):
    print("  %-8s %5d tensors %10.1f MiB" % (tn, n, sz / MiB))
print()
print("kinds of tensor (biggest first): total MiB | count | type | name | shape | layers")
for (kind, tn), (n, sz, shapes, layers) in sorted(kinds.items(), key=lambda kv: -kv[1][1]):
    ls = ""
    if layers:
        lo, hi = min(layers), max(layers)
        ls = "all %d..%d" % (lo, hi) if len(layers) == hi - lo + 1 else ",".join(map(str, sorted(layers)))
        if len(ls) > 60:
            ls = ls[:60] + "..."
    print("  %9.1f | %3d | %-8s | %-44s | %s | %s" % (sz / MiB, n, tn, kind, " ".join(sorted(shapes))[:40], ls))
