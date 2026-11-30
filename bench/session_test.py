# Runs on the server: one multi-turn chat like a coding session, with the prompt cache on. Turn 1 brings a large file, later turns
# add short questions and once a second large block; prints per turn the new prompt tokens, the reading and the writing speed.
# usage: session_test.py [port] [functions in the first file]   (KEYFILE=... for a server with an API key)
import json, os, sys, time, urllib.request
port = int(sys.argv[1]) if len(sys.argv) > 1 else 9941
nf = int(sys.argv[2]) if len(sys.argv) > 2 else 200
hdr = {"Content-Type": "application/json"}
if os.environ.get("KEYFILE"):
    for line in open(os.environ["KEYFILE"]):
        line = line.strip()
        if line and not line.startswith("#"):
            hdr["Authorization"] = "Bearer " + line
            break
def code(n, tag):
    return "".join("def %s_%d(x, factor=%d):\n    \"\"\"Multiply x by factor and clamp the result to %d.\"\"\"\n    result = x * factor\n    if result > %d:\n        return %d\n    return result\n\n\n" % (tag, i, i + 2, 100 + 7*i, 100 + 7*i, 100 + 7*i) for i in range(n))
turns = [("Here is a file from our project:\n\n```python\n" + code(nf, "scale_value") + "```\n\nWrite a pytest file with ten tests for it. Only code.", 300),
         ("Now add a test for negative inputs. Only the new test.", 120),
         ("Which of these functions has the largest clamp limit? One sentence.", 60),
         ("Here is a second file:\n\n```python\n" + code(60, "shift_value") + "```\n\nWrite a small module that imports both files and applies scale_value_3 then shift_value_5 to a list. Only code.", 300),
         ("Rename the main function of that module to run_pipeline and show the whole module again.", 250),
         ("Thanks. Summarize in two sentences what we built.", 80)]
msgs = []
for i, (text, ntok) in enumerate(turns):
    msgs.append({"role": "user", "content": text})
    body = {"messages": msgs, "max_tokens": ntok, "temperature": 0, "stream": False, "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "none"}
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port, json.dumps(body).encode(), hdr)
    t0 = time.time()
    d = json.load(urllib.request.urlopen(req, timeout=1800))
    tm = d.get("timings", {})
    ans = d["choices"][0]["message"].get("content") or ""
    msgs.append({"role": "assistant", "content": ans})
    print("  turn %d: %5d new prompt tokens read at %5.0f tok/s | %3d tokens written at %5.1f tok/s | %5.1f s | %s" % (
        i + 1, tm.get("prompt_n", 0), tm.get("prompt_per_second", 0), tm.get("predicted_n", 0), tm.get("predicted_per_second", 0),
        time.time() - t0, repr(ans[:50])))
