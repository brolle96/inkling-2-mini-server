# Runs on the server: a long prompt (about N functions of code), then 3 different questions, each answered greedily for 32 tokens
# with the top-5 log-probabilities of every written token. usage: long_probe.py OUT.json [REF.json] [port] [functions]
import json, sys, urllib.request
out = sys.argv[1]; ref = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "-" else None
port = int(sys.argv[3]) if len(sys.argv) > 3 else 9941; nf = int(sys.argv[4]) if len(sys.argv) > 4 else 150
words = ["alpha", "bravo", "cedar", "delta", "ember", "flint", "grove", "harbor", "ivory", "jade", "kestrel", "lumen", "maple", "nimbus"]
src = []
for i in range(nf):
    a, b = words[i % 14], words[(i * 5 + 3) % 14]
    src.append("def %s_%s_%d(values, scale=%d):\n    \"\"\"Step %d: combine %s with %s.\"\"\"\n    total = 0\n    for v in values:\n        total += (v * scale + %d) %% %d\n    return total - %d\n" % (a, b, i, i % 7 + 2, i, a, b, i * 3 + 1, i + 11, i % 5))
code = "\n".join(src)
qs = ["# Question: what does the function with number 7 return for an empty list, and why?\n# Answer:",
      "# Task: write a test for the function with number %d.\ndef test_" % (nf // 2),
      "# Summary of this file in one sentence:\n#"]
res = []
for q in qs:
    body = {"prompt": code + "\n\n" + q, "n_predict": 32, "cache_prompt": True, "seed": 3, "temperature": 0, "n_probs": 5, "post_sampling_probs": False}
    r = urllib.request.Request("http://127.0.0.1:%d/completion" % port, json.dumps(body).encode(), {"Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(r, timeout=900))
    toks = []
    for cp in d.get("completion_probabilities", []):
        top = cp.get("top_logprobs") or []
        toks.append([cp.get("token"), {t.get("token"): t.get("logprob") for t in top}])
    res.append({"text": d.get("content"), "n_prompt": d.get("tokens_evaluated"), "toks": toks})
json.dump(res, open(out, "w"))
print("  prompt tokens:", [r["n_prompt"] for r in res])
for r in res:
    print("  ", repr(r["text"][:90]))
if ref:
    old = json.load(open(ref))
    for qi, (a, b) in enumerate(zip(old, res)):
        n = 0; worst = 0.0
        for ta, tb in zip(a["toks"], b["toks"]):
            if ta[0] != tb[0]: break
            n += 1
            for k in set(ta[1]) & set(tb[1]):
                worst = max(worst, abs(ta[1][k] - tb[1][k]))
        print("  question %d against %s: the same first %d of %d tokens; largest log-probability difference in them %.4f" % (qi + 1, ref, n, len(b["toks"]), worst))
