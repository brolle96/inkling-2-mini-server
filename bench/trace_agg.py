import json, sys, collections
# usage: tl_agg.py FILE [window seconds] - share of the last seconds of the trace by thread and event name
path = sys.argv[1]; win = float(sys.argv[2]) if len(sys.argv) > 2 else 6.0
txt = open(path).read().rstrip().rstrip(",")
if not txt.endswith("]"): txt += "]"
ev = json.loads(txt)
tn = {e["tid"]: e["args"]["name"] for e in ev if e.get("ph") == "M" and e["name"] == "thread_name"}
xs = [e for e in ev if e.get("ph") == "X"]
end = max(e["ts"] + e["dur"] for e in xs); t0 = end - win * 1e6
agg = collections.defaultdict(lambda: [0, 0.0])
for e in xs:
    if e["ts"] >= t0:
        import re
        k = (tn.get(e["tid"], str(e["tid"])), re.sub(r"\d+", "N", e["name"])[:60])
        agg[k][0] += 1; agg[k][1] += e["dur"]
for (t, n), (c, us) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:40]:
    print("%5.1f%% of the time  %8d events  %8.1f us each   %-34s %s" % (100.0 * us / (win * 1e6), c, us / c, t[:34], n))
