"""Show how many MiB each layer of a GGUF model file takes, and the big tensors outside the layers.
Used to plan which layers fit on which card.  Runs anywhere Python 3 runs (reads only the file header).

  ssh root@SERVER 'python3 -I - /ai/models/Inkling-2-Mini-UD-Q4_K_M.gguf' < bench/tensor_sizes.py
"""
import os
import re
import struct
import sys
from collections import defaultdict

path = sys.argv[1]
f = open(path, "rb")


def rd(fmt):
    return struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))[0]


def rstr():
    n = rd("Q")
    return f.read(n).decode("utf-8", "replace")


S = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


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
            return None
        for _ in range(n):
            val(et)
        return None


assert f.read(4) == b"GGUF"
rd("I")
nt = rd("Q")
nk = rd("Q")
align = 32
for _ in range(nk):
    k = rstr()
    t = rd("I")
    v = val(t)
    if k == "general.alignment":
        align = v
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
sizes = {}
for i, (off, name, dims, ty) in enumerate(tensors):
    end = tensors[i + 1][0] if i + 1 < len(tensors) else total
    sizes[name] = (end - off, dims, ty)

layer = defaultdict(int)
part = defaultdict(lambda: defaultdict(int))
other = {}
for name, (sz, dims, ty) in sizes.items():
    m = re.match(r"blk\.(\d+)\.(.*)", name)
    if m:
        il = int(m.group(1))
        layer[il] += sz
        rest = m.group(2)
        kind = "experts" if "exps" in rest else ("attention" if "attn" in rest else "other")
        part[il][kind] += sz
    else:
        other[name] = (sz, dims, ty)

MiB = 1048576.0
print("file: %s, %d tensors, %.0f MiB of tensor data" % (os.path.basename(path), nt, total / MiB))
print("layer | MiB | experts | attention | other")
for il in sorted(layer):
    print("%5d | %5.0f | %5.0f | %5.0f | %5.0f" % (il, layer[il] / MiB, part[il]["experts"] / MiB,
                                                 part[il]["attention"] / MiB, part[il]["other"] / MiB))
print("all layers: %.0f MiB" % (sum(layer.values()) / MiB))
print("outside the layers (biggest first):")
for name, (sz, dims, ty) in sorted(other.items(), key=lambda kv: -kv[1][0])[:10]:
    print("  %-40s %7.1f MiB  shape %s  type %d" % (name, sz / MiB, "x".join(map(str, dims)), ty))
