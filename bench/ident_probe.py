# Runs on the server: the same seeded requests give the same text, tool calls and probabilities? Prints one hash per request.
import hashlib, json, os, sys, time, urllib.request
port = int(sys.argv[1]) if len(sys.argv) > 1 else 9941
hdr = {"Content-Type": "application/json"}
if os.environ.get("KEYFILE"):
    for line in open(os.environ["KEYFILE"]):
        line = line.strip()
        if line and not line.startswith("#"):
            hdr["Authorization"] = "Bearer " + line
            break
code = "".join("def scale_value_%d(x, factor=%d):\n    \"\"\"Multiply x by factor and clamp the result to %d.\"\"\"\n    result = x * factor\n    if result > %d:\n        return %d\n    return result\n\n\n" % (i, i + 2, 100 + 7*i, 100 + 7*i, 100 + 7*i) for i in range(150))
sysmsg = {"role": "system", "content": "You are a coding agent. Project file:\n\n```python\n" + code + "```"}
tools = [{"type": "function", "function": {"name": "write_file", "description": "Write a file to disk", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
         {"type": "function", "function": {"name": "read_file", "description": "Read a file from disk", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
def run(label, user, extra, n=300):
    body = {"messages": [sysmsg, {"role": "user", "content": user}], "max_tokens": n, "cache_prompt": True, "stream": False}
    body.update(extra)
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port, json.dumps(body).encode(), hdr)
    t0 = time.time()
    d = json.loads(urllib.request.urlopen(req, timeout=900).read())
    ch = d["choices"][0]; m = ch["message"]
    blob = json.dumps([m.get("content"), m.get("reasoning_content"), m.get("tool_calls") and [(t["function"]["name"], t["function"]["arguments"]) for t in m["tool_calls"]],
                       ch.get("logprobs")], sort_keys=True)
    tm = d.get("timings", {})
    txt = (m.get("content") or m.get("reasoning_content") or json.dumps(m.get("tool_calls")) or "").replace("\n", " ")
    print("  %-44s %s  %3d tokens %5.1f tok/s  %s" % (label, hashlib.sha1(blob.encode()).hexdigest()[:16], d["usage"]["completion_tokens"], tm.get("predicted_per_second", 0), txt[:50]))
run("default sampling, seed 1", "Write a Python class RateLimiter with a token-bucket algorithm, thread safety, type hints and docstrings. Only code.", {"seed": 1})
run("default sampling, seed 2", "Write a Python function that parses ISO 8601 durations into seconds, with tests. Only code.", {"seed": 2})
run("tool call, seed 3", "Create the file notes/todo.md with a short todo list of five items for cleaning up this project. Use the write_file tool.", {"seed": 3, "tools": tools})
run("tool call, seed 4", "Read the file src/config.py with the read_file tool.", {"seed": 4, "tools": tools}, 120)
run("with top 5 probabilities, seed 5", "Explain in three sentences what scale_value_7 does.", {"seed": 5, "logprobs": True, "top_logprobs": 5}, 120)
run("temperature 0.7, seed 6", "Write a Python function that merges overlapping intervals, with tests. Only code.", {"seed": 6, "temperature": 0.7})
run("top_k 40 top_p 0.95 temperature 0.8, seed 7", "Write a Python LRU cache class with type hints. Only code.", {"seed": 7, "top_k": 40, "top_p": 0.95, "temperature": 0.8})
run("default sampling, seed 1 again", "Write a Python class RateLimiter with a token-bucket algorithm, thread safety, type hints and docstrings. Only code.", {"seed": 1})
