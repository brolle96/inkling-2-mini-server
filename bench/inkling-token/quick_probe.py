# Runs on the server: ms per written token at about 9,000 tokens of context (greedy and default sampling), server timings
import json, os, sys, urllib.request
port = int(sys.argv[1]) if len(sys.argv) > 1 else 9941
n = int(sys.argv[2]) if len(sys.argv) > 2 else 300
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
def run(extra, n):
    body = {"messages": msgs, "max_tokens": n, "cache_prompt": True, "stream": False}
    body.update(extra)
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port, json.dumps(body).encode(), hdr)
    d = json.loads(urllib.request.urlopen(req, timeout=900).read())
    return d["timings"]
t = run({"temperature": 0}, 8)
out = ["read %d tokens at %.0f tok/s" % (t["prompt_n"], t["prompt_per_second"])]
for label, extra in (("greedy", {"temperature": 0}), ("default sampling", {"seed": 1}), ("greedy", {"temperature": 0})):
    t = run(extra, n)
    out.append("%s %.2f tok/s = %.3f ms" % (label, t["predicted_per_second"], 1000.0 / t["predicted_per_second"]))
print("  " + " | ".join(out))
