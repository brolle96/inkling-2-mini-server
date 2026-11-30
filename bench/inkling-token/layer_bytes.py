# Runs on the server: per layer of a GGUF file, the bytes of its weights and the bytes one written token reads
# (dense matrices in full, 8 of the 128 experts). python3 -I layer_bytes.py FILE.gguf
import re, struct, sys
from collections import defaultdict
TYPES = {0: "F32", 1: "F16", 8: "Q8_0", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 30: "BF16", 39: "MXFP4", 40: "NVFP4"}
S = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
f = open(sys.argv[1], "rb")
def rd(fmt): return struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))[0]
def rstr(): n = rd("Q"); return f.read(n).decode("utf-8", "replace")
def rval(t):
    if t == 8: return rstr()
    if t == 9:
        et = rd("I"); n = rd("Q")
        if et == 8: return [rstr() for _ in range(n)]
        sz = struct.calcsize(S[et]); f.seek(sz * n, 1); return None
    return rd(S[t])
assert f.read(4) == b"GGUF"; rd("I"); nt = rd("Q"); nk = rd("Q")
meta = {}
for _ in range(nk):
    k = rstr(); t = rd("I"); meta[k] = rval(t)
ts = []
for _ in range(nt):
    name = rstr(); nd = rd("I"); dims = [rd("Q") for _ in range(nd)]; ty = rd("I"); off = rd("Q")
    ts.append((name, dims, ty, off))
ts.sort(key=lambda x: x[3])
end = f.seek(0, 2)
align = meta.get("general.alignment", 32)
sizes = {}
for i, (name, dims, ty, off) in enumerate(ts):
    nxt = ts[i + 1][3] if i + 1 < len(ts) else end - 0
    sizes[name] = nxt - off
per = defaultdict(lambda: [0.0, 0.0, defaultdict(float)])
n_exp = meta.get([k for k in meta if k.endswith("expert_count")][0], 128) if any(k.endswith("expert_count") for k in meta) else 128
for name, dims, ty, off in ts:
    m = re.match(r"blk\.(\d+)\.(.*)", name)
    key = int(m.group(1)) if m else -1
    sz = sizes[name] / 1048576.0
    is_exp = "exps" in name
    per[key][0] += sz
    per[key][1] += sz * 8.0 / n_exp if is_exp else (sz if len(dims) >= 2 else sz)
    per[key][2][("experts " if is_exp else "dense ") + TYPES.get(ty, str(ty))] += sz
print("experts per layer: %s" % n_exp)
for k in sorted(per):
    tot, read, kinds = per[k]
    print("%-6s %7.1f MiB weights, one token reads %6.1f MiB | %s" % ("layer %d" % k if k >= 0 else "other", tot, read, ", ".join("%s %.0f" % (a, b) for a, b in sorted(kinds.items(), key=lambda x: -x[1]))))
