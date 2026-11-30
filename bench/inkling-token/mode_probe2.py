# Runs on the server: per request, ms per token + the AMD card's clock sampled every 2 ms + processor sleep-state use
import collections, glob, json, os, sys, threading, time, urllib.request
port = int(sys.argv[1]) if len(sys.argv) > 1 else 9941
reps = int(sys.argv[2]) if len(sys.argv) > 2 else 12
ntok = int(sys.argv[3]) if len(sys.argv) > 3 else 200
hdr = {"Content-Type": "application/json"}
code = "".join("def scale_value_%d(x, factor=%d):\n    \"\"\"Multiply x by factor and clamp the result to %d.\"\"\"\n    result = x * factor\n    if result > %d:\n        return %d\n    return result\n\n\n" % (i, i + 2, 100 + 7*i, 100 + 7*i, 100 + 7*i) for i in range(150))
msgs = [{"role": "system", "content": "You are a coding agent. Project file:\n\n```python\n" + code + "```"},
        {"role": "user", "content": "Write a Python class RateLimiter with a token-bucket algorithm, thread safety, type hints, docstrings and unittest tests. Only code."}]
amd = [c for c in glob.glob("/sys/class/drm/card?/device") if open(c + "/vendor").read().strip() == "0x1002"][0]
f1 = glob.glob(amd + "/hwmon/hwmon*/freq1_input")[0]
def rd(p):
    try:
        with open(p) as f: return f.read()
    except Exception: return ""
def cstates():
    out = collections.Counter(); tm = collections.Counter()
    for c in range(20):
        for st in glob.glob("/sys/devices/system/cpu/cpu%d/cpuidle/state*" % c):
            name = rd(st + "/name").strip()
            out[name] += int(rd(st + "/usage") or 0); tm[name] += int(rd(st + "/time") or 0)
    return out, tm
def run(extra, n):
    body = {"messages": msgs, "max_tokens": n, "cache_prompt": True, "stream": False}; body.update(extra)
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port, json.dumps(body).encode(), hdr)
    return json.loads(urllib.request.urlopen(req, timeout=900).read())["timings"]
run({"temperature": 0}, 8)
print("  sleep states of this processor: " + ", ".join("%s (wake-up %s us)" % (rd(s + "/name").strip(), rd(s + "/latency").strip()) for s in sorted(glob.glob("/sys/devices/system/cpu/cpu0/cpuidle/state*"))))
for r in range(reps):
    clk = collections.Counter(); stop = [False]
    def watch():
        while not stop[0]:
            clk[int(rd(f1) or 0) // 10000000 * 10] += 1
            time.sleep(0.002)
    w = threading.Thread(target=watch); w.start()
    c0, t0 = cstates()
    t = run({"seed": 1}, ntok)
    c1, t1 = cstates()
    stop[0] = True; w.join()
    ms = 1000.0 / t["predicted_per_second"]
    n = t["predicted_n"]; tot = sum(clk.values())
    print("  %2d: %.3f ms/token %s | AMD clock (MHz: share of samples) %s | sleeps per token: %s" % (r, ms, "SLOW" if ms > 15.85 else "    ",
        " ".join("%d:%d%%" % (k, 100 * v // tot) for k, v in sorted(clk.items())),
        " ".join("%s %.1f (%.2f ms)" % (k, (c1[k] - c0[k]) / n, (t1[k] - t0[k]) / n / 1000.0) for k in c1 if c1[k] - c0[k] > n // 10)))
