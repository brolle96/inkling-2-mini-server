#!/usr/bin/env python3
"""Dump the tokens a llama-server instance writes for the fixed bench prompt, with the top candidates per step.

Used to compare two builds: run it against each, save the output, then run compare_probes.py on the two files.

    ssh root@SERVER 'python3 -I - --port 9941' < bench/probe_tokens.py > a.json
"""
import argparse
import json
import sys
import urllib.request


def build_prompt(n_funcs):
    parts = ["# Utility module: small numeric helpers used by the billing service.\n\n"]
    for i in range(n_funcs):
        limit = 100 + 7 * i
        parts.append(
            f"def scale_value_{i}(x, factor={i + 2}):\n"
            f'    """Multiply x by factor and clamp the result to {limit}."""\n'
            f"    result = x * factor\n"
            f"    if result > {limit}:\n"
            f"        return {limit}\n"
            f"    return result\n\n\n"
        )
    parts.append(
        "# Next helper: return the mean of a list of numbers, or 0.0 for an empty list.\n"
        "def mean_value(values):\n"
    )
    return "".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--funcs", type=int, default=40)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--key-file", default=None, help="API key file (first non-comment line), for servers with a key")
    ap.add_argument("--model", default=None, help="model name, only needed when talking to the router")
    a = ap.parse_args()
    body = {"prompt": build_prompt(a.funcs), "n_predict": a.gen, "temperature": 0, "top_k": 1, "seed": 42,
            "cache_prompt": False, "stream": False, "ignore_eos": True, "n_probs": a.top}
    if a.model:
        body["model"] = a.model
    headers = {"Content-Type": "application/json"}
    if a.key_file:
        key = next(l.strip() for l in open(a.key_file) if l.strip() and not l.startswith("#"))
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(f"http://127.0.0.1:{a.port}/completion", data=json.dumps(body).encode(),
                                 headers=headers)
    with urllib.request.urlopen(req, timeout=1800) as r:
        data = json.load(r)
    steps = []
    for item in data.get("completion_probabilities", []):
        tops = item.get("top_logprobs") or item.get("top_probs") or item.get("probs") or []
        cands = []
        for t in tops:
            lp = t.get("logprob")
            p = t.get("prob")
            cands.append({"token": t.get("token", t.get("tok_str", "")), "id": t.get("id"), "logprob": lp, "prob": p})
        steps.append({"token": item.get("token", item.get("content", "")), "id": item.get("id"), "top": cands})
    json.dump({"content": data.get("content", ""), "steps": steps}, sys.stdout)


if __name__ == "__main__":
    main()
