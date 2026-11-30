# Offline: from a dumped one-token graph (GGML_VK_TEST_DUMP), how many barriers does the present step order need,
# and how many would an order by dependency levels need?
import sys, collections
nodes = []; units = []
for line in open(sys.argv[1]):
    if line.startswith("N "):
        head, name = line.rstrip("\n").split(" | ", 1) if " | " in line else (line.rstrip("\n"), "")
        p = head.split()
        srcs = [tuple(x.split(":")) for x in p[6:]]
        nodes.append(dict(i=int(p[1]), ptr=p[2], op=p[3], vs=p[4][3:], nb=int(p[5][3:]), srcs=srcs, name=name))
    elif line.startswith("U "):
        p = line.split(); units.append(dict(i=int(p[1]), n=int(p[2]) + 1, sync=int(p[3]), mask=int(p[4])))
EMPTY = {"NONE", "RESHAPE", "TRANSPOSE", "VIEW", "PERMUTE"}
byptr = {n["ptr"]: n for n in nodes}
NULL = {"(nil)", "0x0", "0"}
def base(ptr, vs):
    return vs if vs not in NULL else ptr
unit_of = {}
for u, U in enumerate(units):
    for k in range(U["i"], U["i"] + U["n"]): unit_of[k] = u
print("nodes %d, steps %d, barriers now %d, nodes inside steps %d, empty nodes %d" % (len(nodes), len(units), sum(U["sync"] for U in units), len(unit_of), sum(1 for n in nodes if n["op"] in EMPTY)))
# the real node that owns the memory a tensor pointer refers to
def owner(ptr):
    n = byptr.get(ptr)
    if n is None: return ptr                      # a leaf (weights, state, context cache)
    if n["vs"] not in NULL: return owner(n["vs"]) if n["vs"] in byptr else n["vs"]
    return ptr
last_writer = {}; readers = collections.defaultdict(set)
preds = [set() for _ in units]
for u, U in enumerate(units):
    rng = range(U["i"], U["i"] + U["n"])
    inside = {nodes[k]["ptr"] for k in rng}
    reads = set(); writes = set()
    for j, k in enumerate(rng):
        n = nodes[k]
        for sp, sop, svs in n["srcs"]:
            if sp in inside: continue
            reads.add(owner(sp))
        if n["op"] not in EMPTY and (U["mask"] >> j) & 1:
            writes.add(owner(n["ptr"]))
    # nodes of the step that are views of something outside (in-place targets) count as writes above through owner()
    for b in reads:
        if b in last_writer and last_writer[b] != u: preds[u].add(last_writer[b])
    for b in writes:
        if b in last_writer and last_writer[b] != u: preds[u].add(last_writer[b])
        for r in readers[b]:
            if r != u: preds[u].add(r)
    for b in reads: readers[b].add(u)
    for b in writes: last_writer[b] = u; readers[b] = set()
level = [0]*len(units)
for u in range(len(units)):
    level[u] = 1 + max((level[p] for p in preds[u]), default=-1)
nlev = max(level) + 1
print("dependency levels: %d  (an order by levels needs %d barriers; now %d)" % (nlev, nlev - 1, sum(U["sync"] for U in units)))
cnt = collections.Counter(level)
print("steps per level: 1: %d levels, 2: %d, 3: %d, 4+: %d" % (sum(1 for l in cnt.values() if l == 1), sum(1 for l in cnt.values() if l == 2), sum(1 for l in cnt.values() if l == 3), sum(1 for l in cnt.values() if l >= 4)))
# how the present order groups: steps between barriers
g = []; cur = 0
for U in units:
    if U["sync"]: g.append(cur); cur = 0
    cur += 1
g.append(cur)
gc = collections.Counter(g)
print("present groups between barriers: sizes", sorted(gc.items())[:8])
# show one pass in the middle: units with kinds, levels
def kind(U):
    ops = [nodes[k]["op"] for k in range(U["i"], U["i"] + U["n"]) if nodes[k]["op"] not in EMPTY]
    return "+".join(ops[:4]) + ("+.." if len(ops) > 4 else "")
if len(sys.argv) > 2:
    a = int(sys.argv[2]); b = int(sys.argv[3])
    for u in range(a, b):
        U = units[u]
        print("%5d %s L%-4d %-44s preds %s  %s" % (u, "SYNC" if U["sync"] else "    ", level[u], kind(U), sorted(preds[u])[-4:], nodes[U["i"] + U["n"] - 1]["name"][:40]))
