# Runs on the server. A fresh long prompt (N functions of code plus a task), then a long reply through the chat endpoint, streamed:
# prints the writing speed per window of 100 tokens, so one sees how the speed develops after a new prompt.
# usage: ramp.py [functions] [tokens] [port] [task number]
import json, sys, time, urllib.request
nf = int(sys.argv[1]) if len(sys.argv) > 1 else 250
ntok = int(sys.argv[2]) if len(sys.argv) > 2 else 800
port = int(sys.argv[3]) if len(sys.argv) > 3 else 9941
task = int(sys.argv[4]) if len(sys.argv) > 4 else 0
parts = ["# Utility module %d: small numeric helpers used by the billing service.\n\n" % task]
for i in range(nf):
    limit = 100 + 7 * i + task
    parts.append("def scale_value_%d(x, factor=%d):\n    \"\"\"Multiply x by factor and clamp the result to %d.\"\"\"\n    result = x * factor\n    if result > %d:\n        return %d\n    return result\n\n\n" % (i, i + 2, limit, limit, limit))
tasks = ["Write a Python class `RateLimiter` with a token-bucket algorithm, thread safety, a context manager, type hints, docstrings and a full set of pytest tests. Do not explain, only write code.",
         "Write a Rust module that parses a simple INI file into a HashMap, with error types, unit tests and comments. Do not explain, only write code.",
         "Explain in detail, in plain English prose with no code, how a B-tree differs from a red-black tree, when each is used, and how inserts rebalance each of them."]
body = {"messages": [{"role": "user", "content": "Here is a file from our project:\n\n```python\n" + "".join(parts) + "```\n\n" + tasks[task % len(tasks)]}],
        "max_tokens": ntok, "temperature": 0, "stream": True, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "none"}
hdr = {"Content-Type": "application/json"}
import os
if os.environ.get("KEYFILE"):   # the key is read on the server and never printed
    for line in open(os.environ["KEYFILE"]):
        line = line.strip()
        if line and not line.startswith("#"):
            hdr["Authorization"] = "Bearer " + line
            break
req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port, json.dumps(body).encode(), hdr)
t0 = time.time(); ts = []; usage = None
with urllib.request.urlopen(req, timeout=1800) as r:
    for line in r:
        line = line.decode("utf-8", "replace").strip()
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        d = json.loads(line[6:])
        if d.get("timings"): usage = d["timings"]
        ch = d.get("choices") or []
        if ch and (ch[0].get("delta", {}).get("content") or ch[0].get("delta", {}).get("reasoning_content")):
            ts.append(time.time())
if not ts:
    print("no tokens"); sys.exit(1)
w = 100
row = []
for a in range(0, len(ts) - 1, w):
    b = min(a + w, len(ts) - 1)
    if b - a >= 20:
        row.append("%.1f" % ((b - a) / (ts[b] - ts[a])))
tm = usage or {}
print("  task %d: prompt %s tokens read at %.0f tok/s; %d chunks written; tok/s per 100: %s; whole reply %.1f tok/s" % (
    task, tm.get("prompt_n", "?"), tm.get("prompt_per_second", 0), len(ts), " ".join(row), tm.get("predicted_per_second", 0)))
