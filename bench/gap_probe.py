# Runs on the server: time between streamed tokens for a few request forms (same 9,000-token context)
import json, os, sys, time, urllib.request
port = int(sys.argv[1]) if len(sys.argv) > 1 else 9931
hdr = {"Content-Type": "application/json"}
if os.environ.get("KEYFILE"):
    for line in open(os.environ["KEYFILE"]):
        line = line.strip()
        if line and not line.startswith("#"):
            hdr["Authorization"] = "Bearer " + line
            break
code = "".join("def scale_value_%d(x, factor=%d):\n    \"\"\"Multiply x by factor and clamp the result to %d.\"\"\"\n    result = x * factor\n    if result > %d:\n        return %d\n    return result\n\n\n" % (i, i + 2, 100 + 7*i, 100 + 7*i, 100 + 7*i) for i in range(150))
msgs = [{"role": "system", "content": "You are a coding agent. Project file:\n\n```python\n" + code + "```"},
        {"role": "user", "content": "Write a Python class RateLimiter with a token-bucket algorithm, thread safety, type hints, docstrings and unittest tests. Only code."}]
def run(label, extra, n=400):
    body = {"messages": msgs, "max_tokens": n, "cache_prompt": True, "stream": True}
    body.update(extra)
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port, json.dumps(body).encode(), hdr)
    ts = []; tm = {}
    with urllib.request.urlopen(req, timeout=900) as r:
        for line in r:
            line = line.decode("utf-8", "replace").strip()
            if not line.startswith("data: ") or line == "data: [DONE]": continue
            d = json.loads(line[6:])
            if d.get("timings"): tm = d["timings"]
            ch = d.get("choices") or []
            if ch and (ch[0].get("delta", {}).get("content") or ch[0].get("delta", {}).get("reasoning_content") or ch[0].get("delta", {}).get("tool_calls")):
                ts.append(time.perf_counter())
    g = sorted((b - a) * 1000 for a, b in zip(ts, ts[1:]))
    if not g: print("  %s: no gaps" % label); return
    q = lambda p: g[min(len(g) - 1, int(len(g) * p))]
    print("  %-52s %5.1f tok/s by the server | gaps: median %5.2f ms, mean %5.2f, 90%% %5.2f, 99%% %5.2f, max %6.1f | over 25 ms: %d of %d (sum %.0f ms)" % (
        label, tm.get("predicted_per_second", 0), q(0.5), sum(g) / len(g), q(0.9), q(0.99), g[-1], sum(1 for x in g if x > 25), len(g), sum(x for x in g if x > 25)))
run("warm-up", {"temperature": 0}, 8)
run("greedy (temperature 0)", {"temperature": 0})
run("temperature 0.8 but top_k 1 (same tokens as greedy)", {"top_k": 1, "seed": 1})
run("default sampling, seed 1", {"seed": 1})
run("temperature 0.01, top_k 40", {"temperature": 0.01, "seed": 1})
run("greedy again", {"temperature": 0})
