# Next-token probabilities for a few prompts (one token each, top 8). Used to compare two engine settings numerically.
import json, sys, urllib.request
P = ["The capital of France is", "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
     "Water boils at 100 degrees Celsius at sea level because", "SELECT name, age FROM users WHERE",
     "In 1969 the first humans landed on the", "import numpy as np\n\nx = np.array([1, 2, 3])\nprint(x.",
     "The opposite of 'increase' is", "To undo the last git commit but keep the changes, run git"]
res = []
for p in P:
    body = {"prompt": p, "n_predict": 1, "cache_prompt": False, "seed": 3, "temperature": 0, "n_probs": 8, "post_sampling_probs": False}
    r = urllib.request.Request("http://127.0.0.1:9941/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(r, timeout=120))
    cp = d.get("completion_probabilities", [{}])[0]
    top = cp.get("top_logprobs") or cp.get("top_probs") or []
    res.append({(t.get("token") or ""): (t.get("logprob") if "logprob" in t else t.get("prob")) for t in top})
if len(sys.argv) > 2:   # compare with a stored result
    old = json.load(open(sys.argv[2]))
    worst = 0.0; same_top = 0
    for a, b in zip(old, res):
        ta = max(a, key=a.get) if a else None; tb = max(b, key=b.get) if b else None
        same_top += ta == tb
        for k in set(a) & set(b):
            worst = max(worst, abs(a[k] - b[k]))
    print("  against %s: same best token in %d of %d prompts, largest difference of a log-probability among shared top tokens: %.4f" % (sys.argv[2], same_top, len(res), worst))
json.dump(res, open(sys.argv[1], "w"))
print("  best tokens:", [max(x, key=x.get) if x else None for x in res])
