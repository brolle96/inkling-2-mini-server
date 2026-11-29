#!/usr/bin/env python3
"""Next-token probabilities after LONG prompts (several hundred tokens), to compare two engine settings whose
difference lies in how a prompt is read. Same output format and use as probe_next_token.py:

    ssh root@SERVER 'python3 -I - OUT.json [OTHER.json]' < bench/probe_long_prompt.py      (port 9941)

PROBE_SCALE=N in the environment makes the prompts N times as long (1 = about 530 to 710 tokens each); PROBE_ONLY=i runs prompt i only.
"""
import json, os, sys, urllib.request

S = max(1, int(os.environ.get("PROBE_SCALE", "1")))

def code(n0, n):
    out = []
    for i in range(n0, n0 + n):
        out.append("def step_%d(values, factor=%d):\n    \"\"\"Scale the values by factor and keep those above %d.\"\"\"\n"
                   "    result = []\n    for v in values:\n        w = v * factor\n        if w > %d:\n            result.append(w)\n    return result\n" % (i, i + 2, 3*i, 3*i))
    return "\n".join(out)

P = [code(1, 9*S) + "\n# The function that multiplies by 7 is called step_",
     "Meeting notes, project Lighthouse.\n" + "\n".join("- Item %d: the team reviewed task %d, owner %s, due in %d days; status %s." % (
         i, 100 + i, ["Ana", "Ben", "Chen", "Dita", "Eli"][i % 5], 3 + i, ["open", "blocked", "done"][i % 3]) for i in range(1, 25*S + 1)) +
     "\n\nQuestion: who owns item 7?\nAnswer: The owner of item 7 is",
     code(20, 12*S) + "\n\nprint(step_21([1, 2, 3], factor=1))  # prints the list ["]
if os.environ.get("PROBE_ONLY"):   # one prompt only (0, 1 or 2)
    P = [P[int(os.environ["PROBE_ONLY"])]]
res = []
for p in P:
    body = {"prompt": p, "n_predict": 1, "cache_prompt": False, "seed": 3, "temperature": 0, "n_probs": 8, "post_sampling_probs": False}
    r = urllib.request.Request("http://127.0.0.1:9941/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(r, timeout=1800))
    cp = d.get("completion_probabilities", [{}])[0]
    top = cp.get("top_logprobs") or cp.get("top_probs") or []
    res.append({(t.get("token") or ""): (t.get("logprob") if "logprob" in t else t.get("prob")) for t in top})
    print("  prompt of %d tokens, read at %.0f tok/s, best token %r (%.3f)" % (d["timings"]["prompt_n"], d["timings"]["prompt_per_second"],
          max(res[-1], key=res[-1].get), max(res[-1].values())))
if len(sys.argv) > 2:
    old = json.load(open(sys.argv[2]))
    worst = 0.0; same_top = 0; top_diff = 0.0
    for a, b in zip(old, res):
        ta = max(a, key=a.get); tb = max(b, key=b.get)
        same_top += ta == tb
        if ta == tb:
            top_diff = max(top_diff, abs(a[ta] - b[tb]))
        for k in set(a) & set(b):
            worst = max(worst, abs(a[k] - b[k]))
    print("  against %s: same best token in %d of %d prompts; largest difference of the best token's log-probability %.4f, of any shared top token %.4f" % (
        sys.argv[2], same_top, len(res), top_diff, worst))
json.dump(res, open(sys.argv[1], "w"))
