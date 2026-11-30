import json, re, sys, collections
# usage: trace_seq.py FILE LAYER[,LAYER] [overhead_us] - the marks of the given layers in stream order, averaged over the last tokens
path = sys.argv[1]; layers = [int(x) for x in sys.argv[2].split(",")]; ov = float(sys.argv[3]) if len(sys.argv) > 3 else 12.0
txt = open(path).read().rstrip().rstrip(",")
if not txt.endswith("]"): txt += "]"
ev = [e for e in json.loads(txt) if e.get("ph") == "X"]
marks = [e for e in ev if e["name"].startswith("to ")]
tid = collections.Counter(e["tid"] for e in marks).most_common(1)[0][0]
marks = sorted((e for e in marks if e["tid"] == tid), key=lambda e: e["ts"])
outm = [i for i, e in enumerate(marks) if e["name"].startswith("to result_output")]
ntok = min(60, len(outm) - 1)
print("marks per token: %.0f" % ((outm[-1] - outm[-ntok - 1]) / ntok))
for L in layers:
    seqs = collections.OrderedDict()
    for t in range(ntok):
        a, b = outm[-t - 2], outm[-t - 1]
        j = 0
        for i in range(a + 1, b + 1):
            n = re.sub(r" \(.*$", "", marks[i]["name"][3:])
            m = re.search(r"-(\d+)$", n)
            if m and int(m.group(1)) == L:
                k = (j, n); j += 1
                v = seqs.setdefault(k, [0, 0.0]); v[0] += 1; v[1] += marks[i]["dur"]
    tot = 0.0
    print("layer %d:" % L)
    for (j, n), (c, us) in seqs.items():
        if c < ntok // 2: continue
        d = us / c - ov; tot += d
        print("  %6.1f us  -> %s" % (d, n))
    print("  layer %d total %.0f us" % (L, tot))
